"""
weighted_parco_block.py

ParCo의 ParCo Block을 확장하여 신체부위 중요도 가중치를 반영하는 모듈.

사용법:
  이 파일을 ParCo/models/ 디렉토리에 복사한 후,
  trans_best.py에서 import하여 기존 ParCo Block을 대체합니다.

원본 수식:   x_coord = LN(x_i + MLP(y))
수정 수식:   x_coord = LN(x_i + α_i · MLP(y))
            α_i = (max_importance + 1 - importance_i) / max_importance
"""

import torch
import torch.nn as nn


class WeightedParCoBlock(nn.Module):
    """
    Importance-Weighted Part Coordination Block.
    
    기존 ParCo Block과 완전히 호환되며, importance_weight가 None이면
    원본과 동일하게 동작합니다 (backward compatible).
    
    Args:
        in_dim: 입력 차원 (다른 파트 토큰들의 concat 차원, D * (S-1))
        out_dim: 출력 차원 (D)
        num_mlp_layers: MLP 레이어 수 (기본 3)
        max_importance: 중요도 최대값 (기본 5)
    """
    
    def __init__(self, in_dim, out_dim, num_mlp_layers=3, max_importance=5.0):
        super().__init__()
        self.max_importance = max_importance
        
        # MLP: 다른 파트들의 정보를 fusion
        layers = []
        current_dim = in_dim
        for i in range(num_mlp_layers - 1):
            layers.append(nn.Linear(current_dim, out_dim))
            layers.append(nn.GELU())
            current_dim = out_dim
        layers.append(nn.Linear(current_dim, out_dim))
        self.mlp = nn.Sequential(*layers)
        
        # LayerNorm
        self.norm = nn.LayerNorm(out_dim)
        
        # 학습 가능한 alpha baseline (초기 1.0)
        self.alpha_scale = nn.Parameter(torch.ones(1))
    
    def forward(self, x_i, y_concat, importance_weight=None):
        """
        Args:
            x_i: [B, L, D] 현재 파트 i의 토큰
            y_concat: [B, L, D*(S-1)] 다른 파트들의 토큰을 concat한 것
            importance_weight: float 또는 [B] 텐서, 값 범위 1~5
                - None이면 원본 ParCo Block과 동일하게 동작
                - 높을수록 해당 파트의 독립성 유지 (coordination 영향 감소)
        
        Returns:
            x_coord: [B, L, D] coordination 적용된 토큰
        """
        fused = self.mlp(y_concat)  # [B, L, D]
        
        if importance_weight is not None:
            # α = (max + 1 - importance) / max
            # importance=5 → α=0.2 (다른 파트 영향 적게)
            # importance=1 → α=1.0 (다른 파트 영향 많이)
            if isinstance(importance_weight, (int, float)):
                alpha = (self.max_importance + 1.0 - importance_weight) / self.max_importance
            else:
                # [B] 텐서인 경우 → [B, 1, 1]로 reshape
                alpha = (self.max_importance + 1.0 - importance_weight) / self.max_importance
                alpha = alpha.unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1]
            
            alpha = alpha * self.alpha_scale
            fused = alpha * fused
        
        x_coord = self.norm(x_i + fused)
        return x_coord


class WeightedParCoBlockV2(nn.Module):
    """
    V2: Attention-based importance weighting.
    
    MLP fusion 후 softmax temperature로 중요도를 반영.
    중요도가 높으면 temperature가 낮아져 → 날카로운 attention → 자기 유지.
    중요도가 낮으면 temperature가 높아져 → 부드러운 attention → 다른 파트 수용.
    """
    
    def __init__(self, in_dim, out_dim, num_mlp_layers=3, num_parts=6):
        super().__init__()
        self.num_parts = num_parts
        
        # 파트별 attention weight를 계산하는 작은 네트워크
        self.attn_proj_q = nn.Linear(out_dim, out_dim)
        self.attn_proj_k = nn.Linear(out_dim, out_dim)
        
        # MLP
        layers = []
        current_dim = in_dim
        for i in range(num_mlp_layers - 1):
            layers.append(nn.Linear(current_dim, out_dim))
            layers.append(nn.GELU())
            current_dim = out_dim
        layers.append(nn.Linear(current_dim, out_dim))
        self.mlp = nn.Sequential(*layers)
        
        self.norm = nn.LayerNorm(out_dim)
        # temperature scaling 학습
        self.temp_base = nn.Parameter(torch.ones(1))
    
    def forward(self, x_i, y_parts_list, importance_weight=None):
        """
        Args:
            x_i: [B, L, D]
            y_parts_list: list of [B, L, D], 길이 (S-1)
            importance_weight: float 또는 [B], 범위 1~5
        
        Returns:
            x_coord: [B, L, D]
        """
        B, L, D = x_i.shape
        
        # Query: 현재 파트
        q = self.attn_proj_q(x_i)  # [B, L, D]
        
        # Key: 다른 파트들
        keys = torch.stack([self.attn_proj_k(yj) for yj in y_parts_list], dim=2)  # [B, L, S-1, D]
        
        # Attention score
        scores = torch.einsum('bld,blsd->bls', q, keys) / (D ** 0.5)  # [B, L, S-1]
        
        # Temperature 조절 (importance 기반)
        if importance_weight is not None:
            # 중요도 높으면 → temperature 낮게 → 날카로운 attention
            # 중요도 낮으면 → temperature 높게 → 부드러운 attention  
            if isinstance(importance_weight, (int, float)):
                temperature = self.temp_base * (6.0 - importance_weight) / 5.0
            else:
                temperature = self.temp_base * (6.0 - importance_weight).unsqueeze(-1).unsqueeze(-1) / 5.0
            
            temperature = temperature.clamp(min=0.1)  # 너무 낮으면 gradient 문제
            scores = scores / temperature
        
        attn = torch.softmax(scores, dim=-1)  # [B, L, S-1]
        
        # Value: 다른 파트들
        values = torch.stack(y_parts_list, dim=2)  # [B, L, S-1, D]
        fused = torch.einsum('bls,blsd->bld', attn, values)  # [B, L, D]
        
        x_coord = self.norm(x_i + fused)
        return x_coord


# ===========================================================================
# 헬퍼: 기존 ParCo Block 가중치를 WeightedParCoBlock으로 로드
# ===========================================================================

def convert_parco_block_weights(old_state_dict, new_model):
    """
    기존 학습된 ParCo Block의 가중치를 WeightedParCoBlock으로 이전.
    MLP와 LayerNorm 가중치는 그대로 복사, alpha_scale은 1.0으로 초기화.
    
    Args:
        old_state_dict: 기존 ParCo Block의 state_dict
        new_model: WeightedParCoBlock 인스턴스
    """
    new_state = new_model.state_dict()
    
    for key in old_state_dict:
        if key in new_state:
            new_state[key] = old_state_dict[key]
            print(f"  ✓ Loaded: {key}")
        else:
            print(f"  ✗ Skipped (not in new model): {key}")
    
    # alpha_scale은 1.0으로 유지 (원본과 동일한 동작)
    new_state['alpha_scale'] = torch.ones(1)
    
    new_model.load_state_dict(new_state)
    print("  ✓ alpha_scale initialized to 1.0 (backward compatible)")
    return new_model


# ===========================================================================
# 테스트
# ===========================================================================

if __name__ == "__main__":
    # 간단한 테스트
    B, L, D, S = 4, 50, 256, 6  # batch, seq_len, dim, num_parts
    
    # V1 테스트
    print("=" * 50)
    print("V1: WeightedParCoBlock 테스트")
    block_v1 = WeightedParCoBlock(
        in_dim=D * (S - 1),  # 다른 5개 파트의 concat
        out_dim=D,
        num_mlp_layers=3,
    )
    
    x_i = torch.randn(B, L, D)
    y_others = torch.randn(B, L, D * (S - 1))
    
    # 원본 모드 (importance=None)
    out_original = block_v1(x_i, y_others, importance_weight=None)
    print(f"  Original output shape: {out_original.shape}")
    
    # 중요도 높음 (importance=5) → α=0.2
    out_high = block_v1(x_i, y_others, importance_weight=5.0)
    print(f"  High importance output shape: {out_high.shape}")
    
    # 중요도 낮음 (importance=1) → α=1.0
    out_low = block_v1(x_i, y_others, importance_weight=1.0)
    print(f"  Low importance output shape: {out_low.shape}")
    
    # 배치별 다른 중요도
    imp_batch = torch.tensor([5.0, 4.0, 2.0, 1.0])
    out_batch = block_v1(x_i, y_others, importance_weight=imp_batch)
    print(f"  Batch importance output shape: {out_batch.shape}")
    
    # V2 테스트
    print("\n" + "=" * 50)
    print("V2: WeightedParCoBlockV2 (Attention-based) 테스트")
    block_v2 = WeightedParCoBlockV2(
        in_dim=D * (S - 1),
        out_dim=D,
        num_mlp_layers=3,
        num_parts=S,
    )
    
    y_parts = [torch.randn(B, L, D) for _ in range(S - 1)]
    out_v2 = block_v2(x_i, y_parts, importance_weight=3.0)
    print(f"  V2 output shape: {out_v2.shape}")
    
    print("\n✅ 모든 테스트 통과!")
    print(f"  V1 params: {sum(p.numel() for p in block_v1.parameters()):,}")
    print(f"  V2 params: {sum(p.numel() for p in block_v2.parameters()):,}")
