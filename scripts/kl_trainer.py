
import torch
import torch.nn.functional as F
import transformers
from transformers import Trainer

from row_weighted_loss import IGNORE_INDEX, NO_CAP, nll_from_logits, reduce_rows, segment_ids, shifted_targets
from utility import log_info


def load_base_model(
    model_path: str,
    attn_implementation: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> transformers.PreTrainedModel:
    
    base = transformers.AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        attn_implementation=attn_implementation,
    )
    base.to(device)
    base.eval()
    try:
        base.config.use_cache = False
    except Exception:
        pass
    for p in base.parameters():
        p.requires_grad_(False)
    return base


class KLRegularizedTrainer(Trainer):
    

    def __init__(self, *args, kl_coef: float = 0.0, base_model=None, use_lora_base: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.kl_coef = kl_coef
        self.base_model = base_model
        self.use_lora_base = use_lora_base
        self._kl_logged = False
        self.model_accepts_loss_kwargs = False
        self._kl_eval = None
        self._kl_eval_fail = False
        self._kl_select_logged = False

    def _kl_active(self) -> bool:
        return bool(self.kl_coef) and (self.use_lora_base or self.base_model is not None)

    def _base_logits(self, input_ids, attention_mask, position_ids=None, seq_idx=None):
        
        extra = {"seq_idx": seq_idx} if seq_idx is not None else {}
        with torch.no_grad():
            if self.use_lora_base:
                with self.model.disable_adapter():
                    return self.model(
                        input_ids=input_ids, attention_mask=attention_mask,
                        position_ids=position_ids, **extra,
                    ).logits
            if self.base_model.device != input_ids.device:
                self.base_model.to(input_ids.device)
            return self.base_model(
                input_ids=input_ids, attention_mask=attention_mask,
                position_ids=position_ids, **extra,
            ).logits

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        labels = inputs["labels"]
        position_ids = inputs.get("position_ids")
        seq_idx = inputs.get("seq_idx")
        extra = {"seq_idx": seq_idx} if seq_idx is not None else {}

        outputs = model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            **extra,
        )
        logits = outputs.logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        ce_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            label_smoothing=getattr(self.args, "label_smoothing_factor", 0.0) or 0.0,
        )

        aux_loss = getattr(outputs, "aux_loss", None)
        if aux_loss is not None:
            ce_loss = ce_loss + getattr(self.model.config, "router_aux_loss_coef", 0.0) * aux_loss

        kl_tok = None
        if self._kl_active():
            mask = labels != -100
            if mask.any():
                sel_ft = logits[mask]
                base_logits = self._base_logits(input_ids, attention_mask, position_ids)
                sel_base = base_logits[mask]

                ft_log_probs = F.log_softmax(sel_ft, dim=-1)
                base_log_probs = F.log_softmax(sel_base, dim=-1)
                kl_per_token = (ft_log_probs.exp() * (ft_log_probs - base_log_probs)).sum(dim=-1)
                kl = kl_per_token.mean()
                kl_tok = kl_per_token
            else:
                kl = logits.new_zeros(())

            loss = ce_loss + self.kl_coef * kl
            if not self._kl_logged:
                log_info(
                    f"[sn56][kl] ativo kl_coef={self.kl_coef}, "
                    f"fonte={'lora' if self.use_lora_base else 'copia'}, "
                    f"ce={ce_loss.item():.4f}, kl={float(kl):.4f}, loss={loss.item():.4f}"
                )
                self._kl_logged = True
        else:
            loss = ce_loss

        if not model.training:
            self._kl_eval_add(logits, labels, position_ids, attention_mask, kl_tok)

        return (loss, outputs) if return_outputs else loss

    def _kl_eval_add(self, logits, labels, position_ids, attention_mask, kl_tok):
        # Validator terms for one dev batch: per-row token-mean CE (rows split on position_ids),
        # and the KL summed over the same unshifted label mask it pools across the whole set.
        try:
            with torch.no_grad():
                tgt = shifted_targets(labels)
                seg = segment_ids(labels, position_ids, attention_mask)
                idx = (tgt != IGNORE_INDEX).reshape(-1).nonzero(as_tuple=True)[0]
                lg = logits.reshape(-1, logits.shape[-1]).index_select(0, idx)
                terms = reduce_rows(nll_from_logits(lg, tgt.reshape(-1)[idx]), seg.reshape(-1)[idx], NO_CAP)
                dev = terms.row_mean_sum.device
                if kl_tok is not None:
                    kl_sum = kl_tok.detach().to(torch.float64).sum()
                    kl_n = torch.tensor(float(kl_tok.numel()), dtype=torch.float64, device=dev)
                else:
                    kl_sum = torch.zeros((), dtype=torch.float64, device=dev)
                    kl_n = torch.zeros((), dtype=torch.float64, device=dev)
                vec = torch.stack([terms.row_mean_sum.to(torch.float64), terms.n_rows.to(torch.float64),
                                   kl_sum.to(dev), kl_n])
                self._kl_eval = vec if self._kl_eval is None else self._kl_eval + vec.to(self._kl_eval.device)
        except Exception:
            self._kl_eval_fail = True

    def evaluation_loop(self, *args, **kwargs):
        self._kl_eval, self._kl_eval_fail = None, False
        output = super().evaluation_loop(*args, **kwargs)
        prefix = kwargs.get("metric_key_prefix", args[4] if len(args) > 4 else "eval")
        try:
            device = self.args.device
            acc = self._kl_eval if self._kl_eval is not None else torch.zeros(4, dtype=torch.float64, device=device)
            fail = torch.tensor([1.0 if self._kl_eval_fail else 0.0], dtype=torch.float64, device=device)
            vec = torch.cat([acc.to(device), fail])
            if torch.distributed.is_available() and torch.distributed.is_initialized() \
                    and torch.distributed.get_world_size() > 1:
                torch.distributed.all_reduce(vec)
            row_sum, n_rows, kl_sum, kl_n, n_fail = vec.tolist()
            metrics = output.metrics
            if n_rows > 0 and n_fail == 0 and isinstance(metrics, dict):
                ce = row_sum / n_rows
                block = metrics.get(f"{prefix}_loss")
                if block is not None:
                    metrics[f"{prefix}_loss_block"] = block
                metrics[f"{prefix}_ce_macro"] = ce
                if self._kl_active():
                    kl = kl_sum / kl_n if kl_n > 0 else 0.0
                    metrics[f"{prefix}_kl_pooled"] = kl
                    metrics[f"{prefix}_loss"] = ce + float(self.kl_coef) * kl
                else:
                    metrics[f"{prefix}_loss"] = ce
                if not self._kl_select_logged:
                    self._kl_select_logged = True
                    log_info(f"[sn56][deveval] eval_loss = CE média por exemplo ({int(n_rows)} linhas) "
                             f"+ kl_coef x KL agregado por token, como o validador; média por bloco={block}")
        except Exception:
            pass
        self._kl_eval, self._kl_eval_fail = None, False
        return output
