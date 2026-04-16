"""BitDistill — Knowledge Distillation for GwenBitNet. arXiv:2510.13998"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """Loss = L_CE + lambda * L_LD + gamma * L_AD"""

    def __init__(self, temperature: float = 5.0, lambda_ld: float = 1.0,
                 gamma_ad: float = 1e-3, distill_attention: bool = True):
        super().__init__()
        self.temperature = temperature
        self.lambda_ld = lambda_ld
        self.gamma_ad = gamma_ad
        self.distill_attention = distill_attention

    def logit_distillation(self, student_logits: torch.Tensor,
                           teacher_logits: torch.Tensor) -> torch.Tensor:
        T = self.temperature
        student_log_probs = F.log_softmax(student_logits / T, dim=-1)
        teacher_probs = F.softmax(teacher_logits / T, dim=-1)
        kl = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
        return kl * (T * T)

    def attention_distillation(self, student_attentions: list[torch.Tensor],
                               teacher_attentions: list[torch.Tensor]) -> torch.Tensor:
        if not student_attentions or not teacher_attentions:
            return torch.tensor(0.0)

        loss = torch.tensor(0.0, device=student_attentions[0].device)
        n_layers = min(len(student_attentions), len(teacher_attentions))
        start_layer = n_layers - max(n_layers // 4, 1)

        count = 0
        for i in range(start_layer, n_layers):
            s_attn = student_attentions[i]
            t_attn = teacher_attentions[i]
            if s_attn.shape[1] != t_attn.shape[1]:
                min_heads = min(s_attn.shape[1], t_attn.shape[1])
                s_attn = s_attn[:, :min_heads]
                t_attn = t_attn[:, :min_heads]
            s_log = torch.log(s_attn.clamp(min=1e-8))
            t_probs = t_attn.clamp(min=1e-8)
            loss = loss + F.kl_div(s_log, t_probs, reduction="batchmean")
            count += 1

        return loss / max(count, 1)

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                labels: torch.Tensor,
                student_attentions: list[torch.Tensor] | None = None,
                teacher_attentions: list[torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        shift_student = student_logits[..., :-1, :].contiguous()
        shift_teacher = teacher_logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        vocab_size = shift_student.size(-1)
        ce_loss = F.cross_entropy(
            shift_student.view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=-100,
        )

        ld_loss = self.logit_distillation(shift_student, shift_teacher)

        ad_loss = torch.tensor(0.0, device=student_logits.device)
        if self.distill_attention and student_attentions and teacher_attentions:
            ad_loss = self.attention_distillation(student_attentions, teacher_attentions)

        total_loss = ce_loss + self.lambda_ld * ld_loss + self.gamma_ad * ad_loss

        return {"loss": total_loss, "ce_loss": ce_loss, "ld_loss": ld_loss, "ad_loss": ad_loss}


class DistillationTrainer:
    def __init__(self, student: nn.Module, teacher_name: str = "Qwen/Qwen3.5-27B",
                 temperature: float = 5.0, lambda_ld: float = 1.0,
                 gamma_ad: float = 1e-3, distill_attention: bool = False,
                 device: str = "cuda"):
        self.student = student
        self.device = device
        self.teacher_name = teacher_name
        self.criterion = DistillationLoss(
            temperature=temperature, lambda_ld=lambda_ld,
            gamma_ad=gamma_ad, distill_attention=distill_attention,
        )
        self._teacher = None
        self._teacher_loaded = False

    def load_teacher(self):
        if self._teacher_loaded:
            return
        from transformers import AutoModelForCausalLM
        # Clean up previous teacher to avoid VRAM leak
        if self._teacher is not None:
            del self._teacher
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(f"Loading teacher model: {self.teacher_name}...")
        self._teacher = AutoModelForCausalLM.from_pretrained(
            self.teacher_name, torch_dtype=torch.bfloat16,
            trust_remote_code=True, attn_implementation="sdpa",
        )
        self._teacher = self._teacher.to(self.device)
        self._teacher.eval()
        for param in self._teacher.parameters():
            param.requires_grad = False
        teacher_params = sum(p.numel() for p in self._teacher.parameters())
        print(f"Teacher loaded: {teacher_params/1e9:.1f}B params (frozen, bf16)")
        self._teacher_loaded = True

    @property
    def teacher(self) -> nn.Module:
        if not self._teacher_loaded:
            self.load_teacher()
        return self._teacher

    @torch.no_grad()
    def get_teacher_outputs(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = self.teacher(
            input_ids=input_ids,
            output_attentions=self.criterion.distill_attention,
        )
        result = {"logits": outputs.logits.detach()}
        if self.criterion.distill_attention and hasattr(outputs, "attentions"):
            result["attentions"] = [a.detach() for a in outputs.attentions]
        return result

    def compute_loss(self, input_ids: torch.Tensor, labels: torch.Tensor,
                     student_output: dict) -> dict[str, torch.Tensor]:
        teacher_out = self.get_teacher_outputs(input_ids)
        return self.criterion(
            student_logits=student_output["logits"],
            teacher_logits=teacher_out["logits"],
            labels=labels,
            student_attentions=student_output.get("attentions"),
            teacher_attentions=teacher_out.get("attentions"),
        )

    def memory_estimate(self) -> dict[str, float]:
        student_params = sum(p.numel() for p in self.student.parameters())
        teacher_params = sum(p.numel() for p in self.teacher.parameters()) if self._teacher_loaded else 0
        return {
            "student_gb": student_params * 4 / 1e9,
            "teacher_gb": teacher_params * 2 / 1e9,
            "optimizer_gb": student_params * 8 / 1e9,
            "total_estimate_gb": (student_params * 4 + teacher_params * 2 + student_params * 8) / 1e9,
        }
