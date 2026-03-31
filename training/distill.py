"""
BitDistill — Knowledge Distillation from Qwen3-4B (fp16) to GwenBitNet-4B (1.58-bit).

Implements the BitDistill 3-stage pipeline (arXiv:2510.13998):
  Stage 1: SubLN insertion (already in our architecture)
  Stage 2: Continual pre-training with ternary QAT (~10B tokens)
  Stage 3: Distillation fine-tuning (logit KD + attention KD)

The teacher (Qwen3-4B) runs in eval mode, frozen.
The student (GwenBitNet-4B) trains with ternary weights via STE.

Usage:
    # Stage 2: Continual pre-training (warm-up ternary weights)
    python training/train.py --training-config configs/distill_pretrain_config.json

    # Stage 3: Knowledge distillation
    python training/train.py --training-config configs/distill_config.json
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """Combined distillation loss for BitNet student from fp16 teacher.

    Loss = L_CE + lambda * L_LD + gamma * L_AD

    Components:
        L_CE:  Cross-entropy with ground truth labels
        L_LD:  KL divergence on temperature-softened logits (logit distillation)
        L_AD:  KL divergence on attention relation matrices (attention distillation)

    Reference: BitDistill (arXiv:2510.13998), Section 3.3
    """

    def __init__(
        self,
        temperature: float = 5.0,
        lambda_ld: float = 1.0,
        gamma_ad: float = 1e-3,
        distill_attention: bool = True,
    ):
        super().__init__()
        self.temperature = temperature
        self.lambda_ld = lambda_ld
        self.gamma_ad = gamma_ad
        self.distill_attention = distill_attention

    def logit_distillation(
        self, student_logits: torch.Tensor, teacher_logits: torch.Tensor
    ) -> torch.Tensor:
        """KL divergence on temperature-softened logits.

        L_LD = KL(P_teacher || P_student) with temperature scaling.
        """
        T = self.temperature
        student_log_probs = F.log_softmax(student_logits / T, dim=-1)
        teacher_probs = F.softmax(teacher_logits / T, dim=-1)

        # KL(teacher || student) = sum(teacher * log(teacher / student))
        kl = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")

        # Scale by T^2 (standard distillation practice)
        return kl * (T * T)

    def attention_distillation(
        self,
        student_attentions: list[torch.Tensor],
        teacher_attentions: list[torch.Tensor],
    ) -> torch.Tensor:
        """KL divergence on attention relation matrices.

        Aligns the relational structure of attention patterns between
        teacher and student, using the last few layers.
        """
        if not student_attentions or not teacher_attentions:
            return torch.tensor(0.0)

        loss = torch.tensor(0.0, device=student_attentions[0].device)
        n_layers = min(len(student_attentions), len(teacher_attentions))

        # Use last 1/4 of layers (most task-relevant)
        start_layer = n_layers - max(n_layers // 4, 1)

        count = 0
        for i in range(start_layer, n_layers):
            s_attn = student_attentions[i]  # (batch, heads, seq, seq)
            t_attn = teacher_attentions[i]

            # Handle GQA: teacher may have different head count
            if s_attn.shape[1] != t_attn.shape[1]:
                # Repeat KV heads to match query heads or vice versa
                min_heads = min(s_attn.shape[1], t_attn.shape[1])
                s_attn = s_attn[:, :min_heads]
                t_attn = t_attn[:, :min_heads]

            # Compute attention relation matrices: R = softmax(A @ A^T / sqrt(d))
            # A is already attention weights (softmaxed), so R captures relational structure
            s_log = torch.log(s_attn.clamp(min=1e-8))
            t_probs = t_attn.clamp(min=1e-8)

            layer_kl = F.kl_div(s_log, t_probs, reduction="batchmean")
            loss = loss + layer_kl
            count += 1

        return loss / max(count, 1)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        student_attentions: list[torch.Tensor] | None = None,
        teacher_attentions: list[torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute combined distillation loss.

        Args:
            student_logits: Student model output logits (batch, seq, vocab)
            teacher_logits: Teacher model output logits (batch, seq, vocab)
            labels: Ground truth token IDs (batch, seq)
            student_attentions: Optional list of student attention weights per layer
            teacher_attentions: Optional list of teacher attention weights per layer

        Returns:
            Dict with 'loss' (total), 'ce_loss', 'ld_loss', 'ad_loss'
        """
        # Cross-entropy with ground truth
        vocab_size = student_logits.size(-1)
        ce_loss = F.cross_entropy(
            student_logits.view(-1, vocab_size),
            labels.view(-1),
            ignore_index=-100,
        )

        # Logit distillation
        ld_loss = self.logit_distillation(student_logits, teacher_logits)

        # Attention distillation
        ad_loss = torch.tensor(0.0, device=student_logits.device)
        if self.distill_attention and student_attentions and teacher_attentions:
            ad_loss = self.attention_distillation(
                student_attentions, teacher_attentions
            )

        # Combined loss
        total_loss = ce_loss + self.lambda_ld * ld_loss + self.gamma_ad * ad_loss

        return {
            "loss": total_loss,
            "ce_loss": ce_loss,
            "ld_loss": ld_loss,
            "ad_loss": ad_loss,
        }


class DistillationTrainer:
    """Manages teacher-student distillation training.

    The teacher (Qwen3-4B) is loaded once, frozen, and used to generate
    soft targets for the student (GwenBitNet-4B) during training.
    """

    def __init__(
        self,
        student: nn.Module,
        teacher_name: str = "Qwen/Qwen3-4B",
        temperature: float = 5.0,
        lambda_ld: float = 1.0,
        gamma_ad: float = 1e-3,
        distill_attention: bool = False,
        device: str = "cuda",
    ):
        self.student = student
        self.device = device
        self.teacher_name = teacher_name

        # Loss function
        self.criterion = DistillationLoss(
            temperature=temperature,
            lambda_ld=lambda_ld,
            gamma_ad=gamma_ad,
            distill_attention=distill_attention,
        )

        # Teacher loaded lazily to save memory during init
        self._teacher = None
        self._teacher_loaded = False

    def load_teacher(self):
        """Load and freeze the teacher model."""
        if self._teacher_loaded:
            return

        from transformers import AutoModelForCausalLM

        print(f"Loading teacher model: {self.teacher_name}...")
        self._teacher = AutoModelForCausalLM.from_pretrained(
            self.teacher_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="sdpa",
        )
        self._teacher = self._teacher.to(self.device)
        self._teacher.eval()

        # Freeze all teacher parameters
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
    def get_teacher_outputs(
        self, input_ids: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Get teacher model outputs (logits and optionally attention weights)."""
        outputs = self.teacher(
            input_ids=input_ids,
            output_attentions=self.criterion.distill_attention,
        )
        result = {"logits": outputs.logits}
        if self.criterion.distill_attention and hasattr(outputs, "attentions"):
            result["attentions"] = list(outputs.attentions)
        return result

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        student_output: dict,
    ) -> dict[str, torch.Tensor]:
        """Compute distillation loss for one batch.

        Args:
            input_ids: Input token IDs
            labels: Target token IDs
            student_output: Student model forward output dict

        Returns:
            Loss dict with 'loss', 'ce_loss', 'ld_loss', 'ad_loss'
        """
        # Get teacher outputs
        teacher_out = self.get_teacher_outputs(input_ids)

        # Student logits
        student_logits = student_output["logits"]

        # Attention weights (if available)
        student_attns = student_output.get("attentions")
        teacher_attns = teacher_out.get("attentions")

        return self.criterion(
            student_logits=student_logits,
            teacher_logits=teacher_out["logits"],
            labels=labels,
            student_attentions=student_attns,
            teacher_attentions=teacher_attns,
        )

    def memory_estimate(self) -> dict[str, float]:
        """Estimate GPU memory requirements."""
        student_params = sum(
            p.numel() for p in self.student.parameters()
        )
        teacher_params = sum(
            p.numel() for p in self.teacher.parameters()
        ) if self._teacher_loaded else 0

        return {
            "student_gb": student_params * 4 / 1e9,  # fp32 master weights
            "teacher_gb": teacher_params * 2 / 1e9,  # bf16
            "optimizer_gb": student_params * 8 / 1e9,  # AdamW states
            "total_estimate_gb": (
                student_params * 4 + teacher_params * 2 + student_params * 8
            ) / 1e9,
        }
