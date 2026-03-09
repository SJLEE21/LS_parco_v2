"""
HumanML3D 동사 기반 신체부위별 중요도 데이터베이스 및 텍스트 분석 파이프라인

ParCo의 6-part partition에 맞춰 설계:
  - head (머리)
  - torso (몸통)  
  - left_arm (왼팔)
  - right_arm (오른팔)
  - left_leg (왼다리)
  - right_leg (오른다리)

중요도 스케일: 1~5
  1: 거의 관여하지 않음 (해당 부위가 거의 움직이지 않음)
  2: 약간 관여 (보조적/간접적 움직임)
  3: 보통 수준으로 관여 (균형 유지 등)
  4: 상당히 관여 (주요 동작의 일부)
  5: 핵심적으로 관여 (해당 동작의 주된 부위)
"""

import json
import re
from typing import Dict, List, Tuple

# ============================================================================
# PART 1: HumanML3D 동사별 신체부위 중요도 데이터베이스
# ============================================================================
# 
# HumanML3D 데이터셋에서 빈출하는 동사 ~120개에 대해
# LLM 기반으로 각 신체부위별 중요도를 5단계로 평가
# 
# 형식: verb -> {head, torso, left_arm, right_arm, left_leg, right_leg}

VERB_BODY_IMPORTANCE = {
    # === 이동(Locomotion) 관련 동사 ===
    "walk": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "run": {"head": 2, "torso": 4, "left_arm": 3, "right_arm": 3, "left_leg": 5, "right_leg": 5},
    "jog": {"head": 2, "torso": 3, "left_arm": 3, "right_arm": 3, "left_leg": 5, "right_leg": 5},
    "sprint": {"head": 2, "torso": 4, "left_arm": 4, "right_arm": 4, "left_leg": 5, "right_leg": 5},
    "march": {"head": 2, "torso": 3, "left_arm": 4, "right_arm": 4, "left_leg": 5, "right_leg": 5},
    "stride": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "stroll": {"head": 2, "torso": 2, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "step": {"head": 1, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "pace": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "stumble": {"head": 3, "torso": 4, "left_arm": 3, "right_arm": 3, "left_leg": 5, "right_leg": 5},
    "limp": {"head": 2, "torso": 4, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 4},
    "sneak": {"head": 3, "torso": 4, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "tiptoe": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "crawl": {"head": 3, "torso": 5, "left_arm": 5, "right_arm": 5, "left_leg": 5, "right_leg": 5},
    "shuffle": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "wander": {"head": 3, "torso": 2, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},

    # === 점프/뛰기 관련 ===
    "jump": {"head": 2, "torso": 4, "left_arm": 3, "right_arm": 3, "left_leg": 5, "right_leg": 5},
    "hop": {"head": 2, "torso": 4, "left_arm": 3, "right_arm": 3, "left_leg": 5, "right_leg": 5},
    "skip": {"head": 2, "torso": 3, "left_arm": 3, "right_arm": 3, "left_leg": 5, "right_leg": 5},
    "leap": {"head": 2, "torso": 4, "left_arm": 3, "right_arm": 3, "left_leg": 5, "right_leg": 5},
    "bounce": {"head": 3, "torso": 4, "left_arm": 3, "right_arm": 3, "left_leg": 5, "right_leg": 5},
    "land": {"head": 2, "torso": 4, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},

    # === 회전/방향 전환 ===
    "turn": {"head": 4, "torso": 5, "left_arm": 2, "right_arm": 2, "left_leg": 4, "right_leg": 4},
    "spin": {"head": 3, "torso": 5, "left_arm": 3, "right_arm": 3, "left_leg": 4, "right_leg": 4},
    "rotate": {"head": 3, "torso": 5, "left_arm": 2, "right_arm": 2, "left_leg": 4, "right_leg": 4},
    "circle": {"head": 2, "torso": 4, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "pivot": {"head": 3, "torso": 5, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 4},
    "sway": {"head": 3, "torso": 5, "left_arm": 3, "right_arm": 3, "left_leg": 3, "right_leg": 3},
    "twist": {"head": 3, "torso": 5, "left_arm": 3, "right_arm": 3, "left_leg": 3, "right_leg": 3},

    # === 상체/팔 동작 ===
    "wave": {"head": 2, "torso": 2, "left_arm": 2, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "raise": {"head": 2, "torso": 3, "left_arm": 4, "right_arm": 4, "left_leg": 1, "right_leg": 1},
    "lift": {"head": 2, "torso": 4, "left_arm": 5, "right_arm": 5, "left_leg": 3, "right_leg": 3},
    "reach": {"head": 3, "torso": 3, "left_arm": 4, "right_arm": 5, "left_leg": 2, "right_leg": 2},
    "grab": {"head": 3, "torso": 3, "left_arm": 4, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "grasp": {"head": 3, "torso": 3, "left_arm": 4, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "hold": {"head": 2, "torso": 3, "left_arm": 4, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "catch": {"head": 4, "torso": 3, "left_arm": 5, "right_arm": 5, "left_leg": 2, "right_leg": 2},
    "throw": {"head": 3, "torso": 4, "left_arm": 3, "right_arm": 5, "left_leg": 3, "right_leg": 3},
    "toss": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "push": {"head": 2, "torso": 4, "left_arm": 5, "right_arm": 5, "left_leg": 3, "right_leg": 3},
    "pull": {"head": 2, "torso": 4, "left_arm": 5, "right_arm": 5, "left_leg": 3, "right_leg": 3},
    "punch": {"head": 3, "torso": 4, "left_arm": 3, "right_arm": 5, "left_leg": 3, "right_leg": 3},
    "slap": {"head": 3, "torso": 3, "left_arm": 2, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "clap": {"head": 2, "torso": 2, "left_arm": 5, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "point": {"head": 4, "torso": 2, "left_arm": 2, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "gesture": {"head": 3, "torso": 3, "left_arm": 4, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "swing": {"head": 2, "torso": 4, "left_arm": 4, "right_arm": 5, "left_leg": 3, "right_leg": 3},
    "stretch": {"head": 2, "torso": 4, "left_arm": 5, "right_arm": 5, "left_leg": 4, "right_leg": 4},
    "flex": {"head": 2, "torso": 3, "left_arm": 5, "right_arm": 5, "left_leg": 3, "right_leg": 3},
    "fold": {"head": 2, "torso": 3, "left_arm": 5, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "cross": {"head": 2, "torso": 3, "left_arm": 5, "right_arm": 5, "left_leg": 2, "right_leg": 2},
    "scratch": {"head": 3, "torso": 2, "left_arm": 2, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "rub": {"head": 2, "torso": 2, "left_arm": 4, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "wipe": {"head": 3, "torso": 3, "left_arm": 3, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "pat": {"head": 2, "torso": 2, "left_arm": 2, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "tap": {"head": 2, "torso": 2, "left_arm": 2, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "touch": {"head": 3, "torso": 2, "left_arm": 3, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "place": {"head": 3, "torso": 3, "left_arm": 4, "right_arm": 5, "left_leg": 2, "right_leg": 2},
    "put": {"head": 3, "torso": 3, "left_arm": 4, "right_arm": 5, "left_leg": 2, "right_leg": 2},
    "pick": {"head": 3, "torso": 4, "left_arm": 4, "right_arm": 5, "left_leg": 3, "right_leg": 3},
    "drop": {"head": 3, "torso": 2, "left_arm": 4, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "carry": {"head": 2, "torso": 4, "left_arm": 5, "right_arm": 5, "left_leg": 3, "right_leg": 3},
    "hug": {"head": 3, "torso": 4, "left_arm": 5, "right_arm": 5, "left_leg": 2, "right_leg": 2},
    "shake": {"head": 3, "torso": 3, "left_arm": 4, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "stir": {"head": 3, "torso": 2, "left_arm": 3, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "drink": {"head": 5, "torso": 2, "left_arm": 2, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "eat": {"head": 5, "torso": 2, "left_arm": 3, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "type": {"head": 4, "torso": 2, "left_arm": 5, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "write": {"head": 4, "torso": 3, "left_arm": 3, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "play": {"head": 3, "torso": 3, "left_arm": 4, "right_arm": 4, "left_leg": 3, "right_leg": 3},
    "dribble": {"head": 3, "torso": 3, "left_arm": 3, "right_arm": 5, "left_leg": 4, "right_leg": 4},
    "juggle": {"head": 4, "torso": 3, "left_arm": 5, "right_arm": 5, "left_leg": 1, "right_leg": 1},

    # === 다리/발 동작 ===
    "kick": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 3, "right_leg": 5},
    "stomp": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 3, "right_leg": 5},
    "stamp": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 3, "right_leg": 5},
    "squat": {"head": 2, "torso": 4, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "lunge": {"head": 2, "torso": 4, "left_arm": 3, "right_arm": 3, "left_leg": 5, "right_leg": 5},
    "kneel": {"head": 2, "torso": 4, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "crouch": {"head": 3, "torso": 5, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "climb": {"head": 3, "torso": 4, "left_arm": 5, "right_arm": 5, "left_leg": 5, "right_leg": 5},
    "trip": {"head": 3, "torso": 4, "left_arm": 3, "right_arm": 3, "left_leg": 5, "right_leg": 5},
    "fall": {"head": 3, "torso": 5, "left_arm": 4, "right_arm": 4, "left_leg": 4, "right_leg": 4},
    "balance": {"head": 3, "torso": 5, "left_arm": 4, "right_arm": 4, "left_leg": 5, "right_leg": 5},

    # === 앉기/눕기/서기 (자세 변환) ===
    "sit": {"head": 2, "torso": 4, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "stand": {"head": 2, "torso": 4, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "rise": {"head": 2, "torso": 5, "left_arm": 3, "right_arm": 3, "left_leg": 5, "right_leg": 5},
    "lie": {"head": 2, "torso": 5, "left_arm": 3, "right_arm": 3, "left_leg": 4, "right_leg": 4},
    "recline": {"head": 3, "torso": 5, "left_arm": 2, "right_arm": 2, "left_leg": 3, "right_leg": 3},
    "lean": {"head": 3, "torso": 5, "left_arm": 2, "right_arm": 2, "left_leg": 3, "right_leg": 3},
    "bend": {"head": 2, "torso": 5, "left_arm": 3, "right_arm": 3, "left_leg": 4, "right_leg": 4},
    "stoop": {"head": 3, "torso": 5, "left_arm": 3, "right_arm": 3, "left_leg": 4, "right_leg": 4},
    "bow": {"head": 5, "torso": 5, "left_arm": 3, "right_arm": 3, "left_leg": 2, "right_leg": 2},
    "duck": {"head": 5, "torso": 5, "left_arm": 2, "right_arm": 2, "left_leg": 3, "right_leg": 3},
    "dodge": {"head": 4, "torso": 5, "left_arm": 3, "right_arm": 3, "left_leg": 4, "right_leg": 4},

    # === 머리 관련 ===
    "look": {"head": 5, "torso": 2, "left_arm": 1, "right_arm": 1, "left_leg": 1, "right_leg": 1},
    "nod": {"head": 5, "torso": 2, "left_arm": 1, "right_arm": 1, "left_leg": 1, "right_leg": 1},
    "shake_head": {"head": 5, "torso": 2, "left_arm": 1, "right_arm": 1, "left_leg": 1, "right_leg": 1},
    "gaze": {"head": 5, "torso": 2, "left_arm": 1, "right_arm": 1, "left_leg": 1, "right_leg": 1},
    "watch": {"head": 5, "torso": 2, "left_arm": 1, "right_arm": 1, "left_leg": 1, "right_leg": 1},
    "stare": {"head": 5, "torso": 2, "left_arm": 1, "right_arm": 1, "left_leg": 1, "right_leg": 1},
    "glance": {"head": 5, "torso": 2, "left_arm": 1, "right_arm": 1, "left_leg": 1, "right_leg": 1},

    # === 전신 동작 ===
    "dance": {"head": 3, "torso": 5, "left_arm": 4, "right_arm": 4, "left_leg": 5, "right_leg": 5},
    "swim": {"head": 3, "torso": 4, "left_arm": 5, "right_arm": 5, "left_leg": 5, "right_leg": 5},
    "exercise": {"head": 2, "torso": 4, "left_arm": 4, "right_arm": 4, "left_leg": 4, "right_leg": 4},
    "fight": {"head": 3, "torso": 4, "left_arm": 5, "right_arm": 5, "left_leg": 4, "right_leg": 4},
    "box": {"head": 3, "torso": 4, "left_arm": 5, "right_arm": 5, "left_leg": 3, "right_leg": 3},
    "wrestle": {"head": 3, "torso": 5, "left_arm": 5, "right_arm": 5, "left_leg": 4, "right_leg": 4},
    "salute": {"head": 3, "torso": 3, "left_arm": 1, "right_arm": 5, "left_leg": 2, "right_leg": 2},

    # === 감정/표현 관련 ===
    "laugh": {"head": 5, "torso": 4, "left_arm": 3, "right_arm": 3, "left_leg": 1, "right_leg": 1},
    "cry": {"head": 5, "torso": 4, "left_arm": 3, "right_arm": 3, "left_leg": 1, "right_leg": 1},
    "shrug": {"head": 3, "torso": 4, "left_arm": 5, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "cheer": {"head": 3, "torso": 3, "left_arm": 5, "right_arm": 5, "left_leg": 2, "right_leg": 2},
    "celebrate": {"head": 3, "torso": 4, "left_arm": 5, "right_arm": 5, "left_leg": 3, "right_leg": 3},
    "greet": {"head": 4, "torso": 3, "left_arm": 3, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "pray": {"head": 4, "torso": 3, "left_arm": 5, "right_arm": 5, "left_leg": 2, "right_leg": 2},
    "sneeze": {"head": 5, "torso": 4, "left_arm": 3, "right_arm": 3, "left_leg": 1, "right_leg": 1},
    "cough": {"head": 5, "torso": 4, "left_arm": 2, "right_arm": 3, "left_leg": 1, "right_leg": 1},
    "yawn": {"head": 5, "torso": 3, "left_arm": 3, "right_arm": 3, "left_leg": 1, "right_leg": 1},
    "sigh": {"head": 4, "torso": 4, "left_arm": 2, "right_arm": 2, "left_leg": 1, "right_leg": 1},

    # === 일상 동작 ===
    "wait": {"head": 2, "torso": 2, "left_arm": 2, "right_arm": 2, "left_leg": 2, "right_leg": 2},
    "idle": {"head": 2, "torso": 2, "left_arm": 2, "right_arm": 2, "left_leg": 2, "right_leg": 2},
    "rest": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 2, "right_leg": 2},
    "sleep": {"head": 3, "torso": 4, "left_arm": 2, "right_arm": 2, "left_leg": 2, "right_leg": 2},
    "dress": {"head": 3, "torso": 3, "left_arm": 5, "right_arm": 5, "left_leg": 3, "right_leg": 3},
    "undress": {"head": 3, "torso": 3, "left_arm": 5, "right_arm": 5, "left_leg": 3, "right_leg": 3},
    "phone": {"head": 5, "torso": 2, "left_arm": 2, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "text": {"head": 5, "torso": 2, "left_arm": 4, "right_arm": 5, "left_leg": 1, "right_leg": 1},
    "check": {"head": 5, "torso": 2, "left_arm": 3, "right_arm": 4, "left_leg": 1, "right_leg": 1},

    # === 기타 ===
    "stumble": {"head": 3, "torso": 4, "left_arm": 3, "right_arm": 3, "left_leg": 5, "right_leg": 5},
    "stagger": {"head": 3, "torso": 5, "left_arm": 3, "right_arm": 3, "left_leg": 5, "right_leg": 5},
    "slide": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "roll": {"head": 3, "torso": 5, "left_arm": 4, "right_arm": 4, "left_leg": 4, "right_leg": 4},
    "flip": {"head": 3, "torso": 5, "left_arm": 4, "right_arm": 4, "left_leg": 5, "right_leg": 5},
    "cartwheel": {"head": 3, "torso": 5, "left_arm": 5, "right_arm": 5, "left_leg": 5, "right_leg": 5},
    "handstand": {"head": 3, "torso": 5, "left_arm": 5, "right_arm": 5, "left_leg": 4, "right_leg": 4},
    "backflip": {"head": 3, "torso": 5, "left_arm": 4, "right_arm": 4, "left_leg": 5, "right_leg": 5},
    "somersault": {"head": 3, "torso": 5, "left_arm": 4, "right_arm": 4, "left_leg": 5, "right_leg": 5},
    "stumble": {"head": 3, "torso": 4, "left_arm": 3, "right_arm": 3, "left_leg": 5, "right_leg": 5},
    "move": {"head": 2, "torso": 3, "left_arm": 3, "right_arm": 3, "left_leg": 4, "right_leg": 4},
    "stop": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 4, "right_leg": 4},
    "start": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 4, "right_leg": 4},
    "return": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "approach": {"head": 3, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "retreat": {"head": 3, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "back": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "forward": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
    "side": {"head": 2, "torso": 3, "left_arm": 2, "right_arm": 2, "left_leg": 5, "right_leg": 5},
}

# 동사 동의어/변형 매핑 (lemmatized form -> canonical form)
VERB_SYNONYMS = {
    "raising": "raise", "raises": "raise", "raised": "raise",
    "walking": "walk", "walks": "walk", "walked": "walk",
    "running": "run", "runs": "run", "ran": "run",
    "jogging": "jog", "jogs": "jog", "jogged": "jog",
    "jumping": "jump", "jumps": "jump", "jumped": "jump",
    "kicking": "kick", "kicks": "kick", "kicked": "kick",
    "sitting": "sit", "sits": "sit", "sat": "sit",
    "standing": "stand", "stands": "stand", "stood": "stand",
    "throwing": "throw", "throws": "throw", "threw": "throw",
    "catching": "catch", "catches": "catch", "caught": "catch",
    "punching": "punch", "punches": "punch", "punched": "punch",
    "dancing": "dance", "dances": "dance", "danced": "dance",
    "waving": "wave", "waves": "wave", "waved": "wave",
    "lifting": "lift", "lifts": "lift", "lifted": "lift",
    "pushing": "push", "pushes": "push", "pushed": "push",
    "pulling": "pull", "pulls": "pull", "pulled": "pull",
    "bending": "bend", "bends": "bend", "bent": "bend",
    "turning": "turn", "turns": "turn", "turned": "turn",
    "looking": "look", "looks": "look", "looked": "look",
    "watching": "watch", "watches": "watch", "watched": "watch",
    "picking": "pick", "picks": "pick", "picked": "pick",
    "placing": "place", "places": "place", "placed": "place",
    "putting": "put", "puts": "put",
    "reaching": "reach", "reaches": "reach", "reached": "reach",
    "grabbing": "grab", "grabs": "grab", "grabbed": "grab",
    "holding": "hold", "holds": "hold", "held": "hold",
    "stretching": "stretch", "stretches": "stretch", "stretched": "stretch",
    "squatting": "squat", "squats": "squat", "squatted": "squat",
    "kneeling": "kneel", "kneels": "kneel", "kneeled": "kneel", "knelt": "kneel",
    "crouching": "crouch", "crouches": "crouch", "crouched": "crouch",
    "bowing": "bow", "bows": "bow", "bowed": "bow",
    "nodding": "nod", "nods": "nod", "nodded": "nod",
    "clapping": "clap", "claps": "clap", "clapped": "clap",
    "pointing": "point", "points": "point", "pointed": "point",
    "falling": "fall", "falls": "fall", "fell": "fall",
    "crawling": "crawl", "crawls": "crawl", "crawled": "crawl",
    "climbing": "climb", "climbs": "climb", "climbed": "climb",
    "spinning": "spin", "spins": "spin", "spun": "spin",
    "rolling": "roll", "rolls": "roll", "rolled": "roll",
    "sliding": "slide", "slides": "slide", "slid": "slide",
    "stomping": "stomp", "stomps": "stomp", "stomped": "stomp",
    "hopping": "hop", "hops": "hop", "hopped": "hop",
    "skipping": "skip", "skips": "skip", "skipped": "skip",
    "leaping": "leap", "leaps": "leap", "leaped": "leap", "leapt": "leap",
    "landing": "land", "lands": "land", "landed": "land",
    "lying": "lie", "lies": "lie", "lay": "lie", "laid": "lie",
    "rising": "rise", "rises": "rise", "rose": "rise", "risen": "rise",
    "leaning": "lean", "leans": "lean", "leaned": "lean",
    "swinging": "swing", "swings": "swing", "swung": "swing",
    "shaking": "shake", "shakes": "shake", "shook": "shake",
    "exercising": "exercise", "exercises": "exercise",
    "fighting": "fight", "fights": "fight", "fought": "fight",
    "boxing": "box", "boxes": "box", "boxed": "box",
    "praying": "pray", "prays": "pray", "prayed": "pray",
    "laughing": "laugh", "laughs": "laugh", "laughed": "laugh",
    "crying": "cry", "cries": "cry", "cried": "cry",
    "shrugging": "shrug", "shrugs": "shrug", "shrugged": "shrug",
    "greeting": "greet", "greets": "greet", "greeted": "greet",
    "cheering": "cheer", "cheers": "cheer", "cheered": "cheer",
    "celebrating": "celebrate", "celebrates": "celebrate", "celebrated": "celebrate",
    "balancing": "balance", "balances": "balance", "balanced": "balance",
    "sneaking": "sneak", "sneaks": "sneak", "sneaked": "sneak",
    "limping": "limp", "limps": "limp", "limped": "limp",
    "marching": "march", "marches": "march", "marched": "march",
    "strolling": "stroll", "strolls": "stroll", "strolled": "stroll",
    "shuffling": "shuffle", "shuffles": "shuffle", "shuffled": "shuffle",
    "wandering": "wander", "wanders": "wander", "wandered": "wander",
    "drinking": "drink", "drinks": "drink", "drank": "drink",
    "eating": "eat", "eats": "eat", "ate": "eat",
    "typing": "type", "types": "type", "typed": "type",
    "writing": "write", "writes": "write", "wrote": "write",
    "playing": "play", "plays": "play", "played": "play",
    "swimming": "swim", "swims": "swim", "swam": "swim",
    "hugging": "hug", "hugs": "hug", "hugged": "hug",
    "saluting": "salute", "salutes": "salute", "saluted": "salute",
    "texting": "text", "texts": "text", "texted": "text",
    "driving": "drive", "drives": "drive", "drived": "drive",
}

# === [추가] Base 동작으로 우선순위를 가질 이동/전신 동사 정의 ===
LOCOMOTION_VERBS = {
    # 이동
    "walk", "run", "jog", "sprint", "march", "stride", "stroll", "step", "pace",
    "crawl", "shuffle", "wander", "sneak", "limp", "stumble",
    "jump", "hop", "skip", "leap", "climb", "swim", "fly",
    
    # 전신 자세 (이동은 아니지만 Root가 고정되어야 하는 동작)
    "sit", "stand", "lie", "kneel", "crouch", "squat", "rise", "dance", "drive"
}
# 방향/신체부위 한정어가 있을 때 좌우 조정을 위한 키워드
LEFT_KEYWORDS = ["left", "왼", "좌"]
RIGHT_KEYWORDS = ["right", "오른", "우"]

BODY_PARTS = ["head", "torso", "left_arm", "right_arm", "left_leg", "right_leg"]
BODY_PARTS_KR = {
    "head": "머리", "torso": "몸통",
    "left_arm": "왼팔", "right_arm": "오른팔",
    "left_leg": "왼다리", "right_leg": "오른다리",
}


# ============================================================================
# PART 2: 텍스트 분석 파이프라인
# ============================================================================

def normalize_verb(word: str) -> str:
    """동사를 정규화하여 데이터베이스의 키로 변환"""
    word = word.lower().strip()
    if word in VERB_BODY_IMPORTANCE:
        return word
    if word in VERB_SYNONYMS:
        return VERB_SYNONYMS[word]
    return word


def extract_actions_from_text(text: str) -> List[Dict]:
    """
    텍스트에서 행동(동사)을 추출하고, 각 행동에 대한 정보를 반환.
    
    Returns:
        List of dicts, each containing:
        - verb: 정규화된 동사
        - original: 원본 텍스트에서의 동사
        - side_hint: 좌우 힌트 (left/right/both/none)
        - importance: 신체부위별 중요도 dict
    """
    text_lower = text.lower()
    words = re.findall(r'[a-z]+', text_lower)
    
    # 방향/수식어로 자주 쓰이는 단어: 다른 동사와 함께 쓰일 때는 독립 행동으로 취급하지 않음
    DIRECTION_MODIFIERS = {"forward", "back", "side", "backward", "sideways", "around"}
    
    actions = []
    found_verbs = set()
    
    # 먼저 실제 동작 동사를 수집
    real_verbs = set()
    for word in words:
        canonical = normalize_verb(word)
        if canonical in VERB_BODY_IMPORTANCE and canonical not in DIRECTION_MODIFIERS:
            real_verbs.add(canonical)
    
    for i, word in enumerate(words):
        canonical = normalize_verb(word)
        
        # 방향 수식어는 다른 실제 동작이 있으면 건너뜀
        if canonical in DIRECTION_MODIFIERS and real_verbs:
            continue
        
        if canonical in VERB_BODY_IMPORTANCE and canonical not in found_verbs:
            found_verbs.add(canonical)
            
            # 좌우 힌트 판별: 동사 주변 컨텍스트에서 left/right 확인
            context_start = max(0, i - 5)
            context_end = min(len(words), i + 5)
            context = words[context_start:context_end]
            
            side_hint = "both"
            for kw in LEFT_KEYWORDS:
                if kw in context:
                    side_hint = "left"
                    break
            for kw in RIGHT_KEYWORDS:
                if kw in context:
                    if side_hint == "left":
                        side_hint = "both"
                    else:
                        side_hint = "right"
                    break
            
            # 기본 중요도 가져오기
            importance = dict(VERB_BODY_IMPORTANCE[canonical])
            
            # 좌우 힌트에 따라 중요도 조정
            if side_hint == "left":
                # "left hand/arm/leg" 같은 경우: 왼쪽 강화, 오른쪽 약화
                if importance["right_arm"] > importance["left_arm"]:
                    importance["left_arm"], importance["right_arm"] = importance["right_arm"], importance["left_arm"]
                if importance["right_leg"] > importance["left_leg"]:
                    importance["left_leg"], importance["right_leg"] = importance["right_leg"], importance["left_leg"]
            elif side_hint == "right":
                # "right hand/arm/leg" 같은 경우: 오른쪽 강화 (기본값이므로 변경 없음)
                pass
            
            actions.append({
                "verb": canonical,
                "original": word,
                "side_hint": side_hint,
                "importance": importance,
            })
    
    return actions


def compute_composite_importance(actions: List[Dict]) -> Dict[str, float]:
    """
    여러 행동이 결합될 때, 각 신체부위의 최종 중요도를 계산.
    각 행동의 중요도를 가중 평균이 아닌 max-pool 방식으로 결합.
    (각 신체부위에서 가장 높은 중요도를 가진 행동이 해당 부위를 지배)
    
    Returns:
        Dict[str, float]: 각 신체부위별 최종 중요도 (1~5)
    """
    if not actions:
        return {bp: 3.0 for bp in BODY_PARTS}
    
    if len(actions) == 1:
        return {bp: float(actions[0]["importance"][bp]) for bp in BODY_PARTS}
    
    composite = {}
    for bp in BODY_PARTS:
        values = [a["importance"][bp] for a in actions]
        # Max-pool: 해당 부위에서 가장 높은 중요도를 가진 동작이 지배
        composite[bp] = float(max(values))
    
    return composite


def compute_blend_weights(action_a: Dict, action_b: Dict) -> Dict[str, Tuple[float, float]]:
    """
    두 동작(A, B)을 합성할 때, 각 신체부위에서 A와 B의 블렌딩 비율을 계산.
    
    ParCo 합성 시:
    - 각 신체부위마다, 어떤 동작의 중요도가 더 높은지에 따라 블렌딩 비율 결정
    - 중요도가 동일하면 50:50
    
    Args:
        action_a: 첫 번째 동작 (base motion)
        action_b: 두 번째 동작 (add motion)
    
    Returns:
        Dict[str, Tuple[float, float]]: 각 신체부위별 (weight_a, weight_b) 튜플
        weight_a + weight_b = 1.0
    """
    weights = {}
    
    for bp in BODY_PARTS:
        imp_a = action_a["importance"][bp]
        imp_b = action_b["importance"][bp]
        
        total = imp_a + imp_b
        if total == 0:
            weights[bp] = (0.5, 0.5)
        else:
            w_a = imp_a / total
            w_b = imp_b / total
            weights[bp] = (round(w_a, 3), round(w_b, 3))
    
    return weights


def analyze_text(text: str, verbose: bool = True) -> Dict:
    """
    수정된 로직 (v2):
    - Locomotion First: 이동 동사가 있으면 무조건 Base가 됨
    - Group Modifiers: 나머지 동작은 모두 하나로 합쳐서(Modifier) Base와 경쟁함
    """
    actions = extract_actions_from_text(text)
    composite = compute_composite_importance(actions)
    
    result = {
        "input_text": text,
        "num_actions": len(actions),
        "actions": actions,
        "composite_importance": composite,
    }

    # === [수정된 로직] 1 vs 다수 블렌딩 & Base 우선순위 적용 ===
    if len(actions) >= 2:
        # 1. Base 동작 찾기 (Locomotion 우선)
        base_index = -1
        for i, action in enumerate(actions):
            if action['verb'] in LOCOMOTION_VERBS:
                base_index = i
                break
        
        # Locomotion 동사가 없으면 그냥 첫 번째 동작을 Base로
        if base_index == -1: base_index = 0
            
        base_action = actions[base_index]
        
        # 2. 나머지는 모두 Modifier로 분류
        modifiers = [act for i, act in enumerate(actions) if i != base_index]
        
        # 3. Modifier가 여러 개라면 하나로 통합 (Max Pooling)
        if len(modifiers) > 0:
            combined_mod_importance = compute_composite_importance(modifiers)
            
            # 통합된 Modifier 객체 생성 (이름: "look & phone")
            modifier_names = " & ".join([m['verb'] for m in modifiers])
            combined_modifier_action = {
                "verb": modifier_names,  
                "importance": combined_mod_importance
            }
            
            # 4. [Base] vs [Combined Modifier] 블렌딩 가중치 계산
            blend_weights = compute_blend_weights(base_action, combined_modifier_action)
            
            result["blend_weights"] = blend_weights
            
            # 블렌딩에 사용된 실제 이름 저장 (출력용)
            result["blending_names"] = (base_action['verb'], combined_modifier_action['verb'])
    # === [수정 끝] ===
    
    if verbose:
        print_analysis(result)
    
    return result


def print_analysis(result: Dict):
    """분석 결과를 보기 좋게 출력"""
    print("=" * 70)
    print(f"📝 입력 텍스트: {result['input_text']}")
    print(f"🎯 감지된 행동 수: {result['num_actions']}")
    print("-" * 70)
    
    for i, action in enumerate(result["actions"]):
        print(f"\n  🏃 행동 {i+1}: '{action['verb']}' (원문: '{action['original']}')")
        print(f"     좌우 힌트: {action['side_hint']}")
        print(f"     신체부위별 중요도:")
        for bp in BODY_PARTS:
            bar = "█" * action["importance"][bp] + "░" * (5 - action["importance"][bp])
            print(f"       {BODY_PARTS_KR[bp]:>4} ({bp:>10}): [{bar}] {action['importance'][bp]}/5")
    
    print(f"\n{'─' * 70}")
    print(f"  📊 종합 신체부위별 중요도 (max-pool):")
    for bp in BODY_PARTS:
        val = result["composite_importance"][bp]
        bar = "█" * int(val) + "░" * (5 - int(val))
        print(f"       {BODY_PARTS_KR[bp]:>4} ({bp:>10}): [{bar}] {val}/5")
    
    if "blend_weights" in result:
        # 블렌딩 대상 이름 결정 (수정됨)
        if "blending_names" in result:
            a_name, b_name = result["blending_names"]
        else:
            a_name = result["actions"][0]["verb"]
            b_name = result["actions"][1]["verb"]
            
        print(f"\n{'─' * 70}")
        print(f"  ⚖️  블렌딩 가중치 ('{a_name}' vs '{b_name}'):")
        print(f"  {'신체부위':>16}  {'':>5}  {a_name:>10}  {b_name:>10}")
        for bp in BODY_PARTS:
            wa, wb = result["blend_weights"][bp]
            # 시각적 표시
            bar_a = "▓" * round(wa * 10)
            bar_b = "▒" * round(wb * 10)
            dom = f"← {a_name}" if wa > wb else f"→ {b_name}" if wb > wa else "  균등"
            print(f"       {BODY_PARTS_KR[bp]:>4} ({bp:>10}):  {wa:>5.1%}   {wb:>5.1%}   {bar_a}{bar_b}  {dom}")
    
    print("=" * 70)


# ============================================================================
# PART 3: 테스트 & 데모
# ============================================================================

if __name__ == "__main__":
    print("\n" + "🔬 " * 20)
    print("ParCo 확장: 텍스트 기반 신체부위별 중요도 분석 시스템")
    print("🔬 " * 20 + "\n")
    
    # 테스트 케이스들
    test_texts = [
        # 1) 기본 단일 동작
        "a person walks forward",
        
        # 2) 두 동작 합성 - 스마트폰 보면서 걷기
        "a person walks while looking at their phone",
        
        # 3) 왼손 동작 포함
        "a person waves their left hand while walking",
        
        # 4) 복합 동작
        "a person jumps and then kicks with their right leg",
        
        # 5) 전신 동작
        "a person is dancing happily",
        
        # 6) 상체 위주 동작 합성
        "a person sits and stretches their arms",
        
        # 7) HumanML3D 스타일 텍스트
        "a person is having a hearty laugh and makes a jovial motion with their left hand",
        
        # 8) 복잡한 시퀀스
        "a man steps back, picks something up and puts it to his head",
        
        # 9) 걷기 + 전화
        "someone walks forward while talking on the phone",
        
        # 10) 좌우 비대칭
        "a person throws a ball with their right hand while standing on their left leg",
    ]
    
    all_results = []
    for text in test_texts:
        result = analyze_text(text, verbose=True)
        all_results.append(result)
        print()
    
    # JSON 형태로도 저장
    output_data = {
        "verb_database": VERB_BODY_IMPORTANCE,
        "verb_count": len(VERB_BODY_IMPORTANCE),
        "body_parts": BODY_PARTS,
        "test_results": [
            {
                "input": r["input_text"],
                "num_actions": r["num_actions"],
                "actions": [
                    {"verb": a["verb"], "side": a["side_hint"], "importance": a["importance"]}
                    for a in r["actions"]
                ],
                "composite": r["composite_importance"],
                "blend_weights": r.get("blend_weights"),
            }
            for r in all_results
        ],
    }
    
    with open("/home/claude/verb_body_importance_db.json", "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ 동사 데이터베이스: {len(VERB_BODY_IMPORTANCE)}개 동사 등록")
    print(f"✅ JSON 데이터 저장 완료: verb_body_importance_db.json")
    print(f"✅ 테스트 완료: {len(test_texts)}개 텍스트 분석")

# ============================================================================
# PART 4: ParCo 통합을 위한 가중치 변환
# ============================================================================

# ParCo의 6-part 인덱스 순서 (코드상 순서)
PARCO_PARTS = ["r_arm", "l_arm", "r_leg", "l_leg", "backbone", "root"]
PARCO_PART_INDEX = {name: idx for idx, name in enumerate(PARCO_PARTS)}

def get_parco_blend_weights(text_a: str, text_b: str) -> dict:
    """
    두 텍스트(text_a, text_b)에 대해 ParCo의 6-part 형식으로
    블렌딩 가중치를 반환.
    
    Args:
        text_a: 첫 번째 동작 텍스트 (예: "walking forward")
        text_b: 두 번째 동작 텍스트 (예: "looking at phone")
    
    Returns:
        dict with:
        - 'weights_a': [float × 6] - ParCo 파트 순서로 text_a의 가중치
        - 'weights_b': [float × 6] - ParCo 파트 순서로 text_b의 가중치  
        - 'part_names': ParCo 파트 이름 리스트
    """
    actions_a = extract_actions_from_text(text_a)
    actions_b = extract_actions_from_text(text_b)
    
    # 각 텍스트의 종합 중요도 계산
    comp_a = compute_composite_importance(actions_a)
    comp_b = compute_composite_importance(actions_b)
    
    weights_a = []
    weights_b = []
    
    for parco_part in PARCO_PARTS:
        if parco_part == "r_arm":
            imp_a = comp_a["right_arm"]
            imp_b = comp_b["right_arm"]
        elif parco_part == "l_arm":
            imp_a = comp_a["left_arm"]
            imp_b = comp_b["left_arm"]
        elif parco_part == "r_leg":
            imp_a = comp_a["right_leg"]
            imp_b = comp_b["right_leg"]
        elif parco_part == "l_leg":
            imp_a = comp_a["left_leg"]
            imp_b = comp_b["left_leg"]
        elif parco_part == "backbone":
            # Backbone = head와 torso의 평균
            imp_a = (comp_a["head"] + comp_a["torso"]) / 2.0
            imp_b = (comp_b["head"] + comp_b["torso"]) / 2.0
        elif parco_part == "root":
            # Root = 전체 파트의 평균 (이동성 반영)
            imp_a = sum(comp_a.values()) / len(comp_a)
            imp_b = sum(comp_b.values()) / len(comp_b)
        
        total = imp_a + imp_b
        if total == 0:
            weights_a.append(0.5)
            weights_b.append(0.5)
        else:
            weights_a.append(imp_a / total)
            weights_b.append(imp_b / total)
    
    return {
        'weights_a': weights_a,
        'weights_b': weights_b,
        'part_names': PARCO_PARTS,
    }


def get_parco_importance_vector(text: str) -> list:
    """
    단일 텍스트에 대해 ParCo 6-part 형식의 중요도 벡터 반환.
    값은 1~5 범위, ParCo의 Part Coordination에서 temperature로 사용 가능.
    
    Returns:
        [float × 6] - ParCo 파트 순서
    """
    actions = extract_actions_from_text(text)
    comp = compute_composite_importance(actions)
    
    importance = []
    for parco_part in PARCO_PARTS:
        if parco_part == "r_arm":
            importance.append(comp["right_arm"])
        elif parco_part == "l_arm":
            importance.append(comp["left_arm"])
        elif parco_part == "r_leg":
            importance.append(comp["right_leg"])
        elif parco_part == "l_leg":
            importance.append(comp["left_leg"])
        elif parco_part == "backbone":
            importance.append((comp["head"] + comp["torso"]) / 2.0)
        elif parco_part == "root":
            importance.append(sum(comp.values()) / len(comp))
    
    return importance