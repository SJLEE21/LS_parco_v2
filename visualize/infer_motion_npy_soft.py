import os
import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import json
import re
import clip
import datetime


from dataset import dataset_TM_eval_bodypart

import models.vqvae_bodypart as vqvae_bodypart
import models.t2m_trans_bodypart as trans_bodypart

from options.get_eval_option import get_opt
from models.evaluator_wrapper import EvaluatorModelWrapper

import utils.utils_model as utils_model
import utils.eval_bodypart as eval_bodypart
from utils.word_vectorizer import WordVectorizer
from utils.misc import EasyDict
from utils.motion_process import recover_from_ric
import visualize.plot_3d_global as plot_3d

import argparse
import warnings

from body_part_importance import get_parco_importance_vector, analyze_text
from body_part_importance import VERB_BODY_IMPORTANCE

# [추가] Inference 시 "run"의 상체/팔 중요도 강제 하향 조정 (충돌 방지 테스트)
VERB_BODY_IMPORTANCE["run"] = {"head": 1, "torso": 1, "left_arm": 1, "right_arm": 1, "left_leg": 5, "right_leg": 5}
VERB_BODY_IMPORTANCE["walk"] = {"head": 1, "torso": 1, "left_arm": 1, "right_arm": 1, "left_leg": 6, "right_leg": 6}
VERB_BODY_IMPORTANCE["drink"] = {"head": 6, "torso": 1, "left_arm": 1, "right_arm": 6, "left_leg": 1, "right_leg": 1}
VERB_BODY_IMPORTANCE["raise"]: {"head": 2, "torso": 1, "left_arm": 1, "right_arm": 5, "left_leg": 1, "right_leg": 1}
VERB_BODY_IMPORTANCE["kick"]: {"head": 2, "torso": 2, "left_arm": 1, "right_arm": 1, "left_leg": 5, "right_leg": 5}

## ver1 fix
def text_to_parco_importance(text: str):
    # get_parco_importance_vector: [R_Arm, L_Arm, R_Leg, L_Leg, Backbone, Root]
    imp = get_parco_importance_vector(text)
    # ParCo parts order: [Root, R_Leg, L_Leg, Backbone, R_Arm, L_Arm]
    return [imp[5], imp[2], imp[3], imp[4], imp[0], imp[1]]

warnings.filterwarnings('ignore')

def make_infer_out_dir(outdir, input_text):
    # 날짜시간
    now = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # 파일명 안전 처리
    text = input_text.strip()
    text = text.replace(" ", "_")
    text = re.sub(r"[^\w가-힣_-]", "", text)
    text = text[:50]  # 너무 길면 컷

    folder_name = f"{now}-{text}"
    return os.path.join(outdir, folder_name)

parser = argparse.ArgumentParser(description='Infer to get the motions in .npy format, will be used by visualization',
                                 add_help=True,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--eval-exp-dir', type=str, help='The experiment directory storing trained transformer')
parser.add_argument('--select-ckpt', type=str, help='Select which ckpt for use: [last, fid, div, top1, matching]')
parser.add_argument('--infer-mode', type=str, help='Select inferring mode: [testset, userinput]')
parser.add_argument('--input-text', type=str, help='Text for generating motion')
parser.add_argument("--fixed-seed", action='store_true', help="Use the same seed used in training, otherwise set the seed randomly")
parser.add_argument("--skip-path-check", action='store_true', help="Skip check of path consistency")

test_args = parser.parse_args()

assert test_args.select_ckpt in ['last', 'fid', 'div', 'top1', 'matching']
assert test_args.infer_mode in ['testset', 'userinput']

eval_exp_dir = test_args.eval_exp_dir
select_ckpt = test_args.select_ckpt
infer_mode = test_args.infer_mode
fixed_seed = test_args.fixed_seed
skip_path_check = test_args.skip_path_check


assert select_ckpt in [
    'last',  # last  saved ckpt
    'fid',  # best FID ckpt
    'div',  # best diversity ckpt
    'top1',  # best top-1 R-precision
    'matching',  # MM-Dist: Multimodal Distance
]


trans_config_path = os.path.join(eval_exp_dir, 'train_config.json')

# Checkpoint path
if select_ckpt == 'last':
    trans_ckpt_path = os.path.join(eval_exp_dir, 'net_' + select_ckpt + '.pth')
else:
    trans_ckpt_path = os.path.join(eval_exp_dir, 'net_best_' + select_ckpt + '.pth')

with open(trans_config_path, 'r') as f:
    trans_config_dict = json.load(f)  # dict
args = EasyDict(trans_config_dict)

vqvae_train_args = EasyDict(args.vqvae_train_args)

if fixed_seed:
    torch.manual_seed(args.seed)
    test_args.seed = args.seed
else:
    random_seed = torch.randint(0,256,[])
    test_args.seed = int(random_seed)
    print('random_seed:', random_seed)
    torch.manual_seed(random_seed)


if skip_path_check:
    print('\n Skip check of path consistency\n')
else:
    print('\n Checking path consistency...\n')
    print(eval_exp_dir)
    print(args.run_dir)
    assert os.path.samefile(eval_exp_dir, args.run_dir)



# Pick output directory.
prev_run_dirs = []
outdir = 'output/visualize'
if os.path.isdir(outdir):
    prev_run_dirs = [x for x in os.listdir(outdir) if os.path.isdir(os.path.join(outdir, x))]
prev_run_ids = [re.match(r'^\d+', x) for x in prev_run_dirs]
prev_run_ids = [int(x.group()) for x in prev_run_ids if x is not None]
cur_run_id = max(prev_run_ids, default=-1) + 1
input_text = test_args.input_text  # user input text
infer_out_dir = make_infer_out_dir(outdir, input_text)
print('Creating output directory...')
os.makedirs(infer_out_dir, exist_ok=False)



##### ---- Logger ---- #####
test_args.trans_training_config = trans_config_dict
test_args.infer_out_dir = infer_out_dir

logger = utils_model.get_logger(infer_out_dir)
writer = SummaryWriter(infer_out_dir)
logger.info(json.dumps(vars(test_args), indent=4, sort_keys=True))

# save the config
test_args.args_save_dir = os.path.join(infer_out_dir, 'infer_config.json')
args_dict = vars(test_args)
with open(test_args.args_save_dir, 'wt') as f:
    json.dump(args_dict, f, indent=4)



##### ---- Network ---- #####

## load clip model and datasets
clip_model, clip_preprocess = clip.load("ViT-B/32", device=torch.device('cuda'), jit=False)  # Must set jit=False for training
clip.model.convert_weights(clip_model)  # Actually this line is unnecessary since clip by default already on float16
clip_model.eval()
for p in clip_model.parameters():
    p.requires_grad = False



print('constructing vqvae')
ParCo_vqvae = vqvae_bodypart.HumanVQVAEBodyPart(
    vqvae_train_args,  # use args to define different parameters in different quantizers
    vqvae_train_args['vqvae_arch_cfg']['parts_code_nb'],
    vqvae_train_args['vqvae_arch_cfg']['parts_code_dim'],
    vqvae_train_args['vqvae_arch_cfg']['parts_output_dim'],
    vqvae_train_args['vqvae_arch_cfg']['parts_hidden_dim'],
    vqvae_train_args['down_t'],
    vqvae_train_args['stride_t'],
    vqvae_train_args['depth'],
    vqvae_train_args['dilation_growth_rate'],
    vqvae_train_args['vq_act'],
    vqvae_train_args['vq_norm']
)

print('loading checkpoint from {}'.format(args.vqvae_ckpt_path))
ckpt = torch.load(args.vqvae_ckpt_path, map_location='cpu')
ParCo_vqvae.load_state_dict(ckpt['net'], strict=True)
ParCo_vqvae.eval()
ParCo_vqvae.cuda()



ParCo_transformer = trans_bodypart.TransformerFuseHiddenDim(

    clip_dim=args.clip_dim,
    block_size=args.block_size,
    num_layers=args.num_layers,
    n_head=args.n_head_gpt,
    drop_out_rate=args.drop_out_rate,
    fc_rate=args.ff_rate,

    # FusionModule
    use_fuse=args.use_fuse,
    fuse_ver=args.fuse_ver,
    alpha=args.alpha,

    parts_code_nb=args.trans_arch_cfg['parts_code_nb'],
    parts_embed_dim=args.trans_arch_cfg['parts_embed_dim'],
    num_mlp_layers=args.trans_arch_cfg['num_mlp_layers'],
    fusev2_sub_mlp_out_features=args.trans_arch_cfg['fusev2_sub_mlp_out_features'],
    fusev2_sub_mlp_num_layers=args.trans_arch_cfg['fusev2_sub_mlp_num_layers'],
    fusev2_head_mlp_num_layers=args.trans_arch_cfg['fusev2_head_mlp_num_layers'],

)


print('loading transformer checkpoint from {}'.format(trans_ckpt_path))
ckpt = torch.load(trans_ckpt_path, map_location='cpu')
ParCo_transformer.load_state_dict(ckpt['trans'], strict=True)
ParCo_transformer.eval() #ParCo_transformer.train() 를 eval로 변경
ParCo_transformer.cuda()

print('Done')




if infer_mode == 'userinput':
    print('Start inference given user input text...')
    from dataset.dataset_VQ_bodypart import whole2parts, parts2whole
    from body_part_importance import analyze_text  # 분석 모듈 임포트

    # 1. 텍스트 분석 및 Base 동작 추출
    analysis = analyze_text(input_text)
    
    # Base 동작 찾기 (Locomotion 우선 로직에 의해 선정된 것)
    if 'blending_info' in analysis:
        base_verb = analysis['blending_info']['base_selected']
    else:
        base_verb = analysis['actions'][0]['verb']
        
    print(f"🔍 Detected Base Action: '{base_verb}'")

    # 2. Base 동작의 적정 길이 측정 (Reference Generation)
    # 간단한 문장으로 Base 동작만 생성해봅니다. (예: "A person walks")
    base_prompt = f"A person {base_verb}s"
    print(f"📏 Measuring length from base prompt: '{base_prompt}'")
    
    text_token_base = clip.tokenize([base_prompt], truncate=True).cuda()
    feat_base = clip_model.encode_text(text_token_base).float()
    
    # Base 모션 생성 (길이 측정용)
    index_base = ParCo_transformer.sample(feat_base, True)
    
    # 생성된 Base 모션의 길이 (프레임 수)
    # index_base는 리스트 형태 [Root, R_Leg, ...] 이므로 첫 번째 파트의 길이를 참조
    target_len = index_base[0].shape[1]
    print(f"🎯 Target Length (from Base): {target_len} frames")

    # 3. 실제 타겟 모션 생성 (Full Text)
    print(f"🎬 Generating full motion: '{input_text}'")
    text_token_tgt = clip.tokenize([input_text], truncate=True).cuda()
    feat_tgt = clip_model.encode_text(text_token_tgt).float()
    
    index_tgt = ParCo_transformer.sample(feat_tgt, True)
    current_len = index_tgt[0].shape[1]
    print(f"   Initial generated length: {current_len} frames")

    # 4. 길이 보정 (Extension Logic)
    # Phone 동작 때문에 짧게 생성되었다면, Base 길이만큼 반복해서 늘려줍니다.
    if current_len < target_len:
        print(f"⚠️ Motion is too short! Extending {current_len} -> {target_len} frames...")
        
        index_tgt_extended = []
        for part_idx in range(len(index_tgt)):
            curr_part = index_tgt[part_idx] # (1, T)
            
            # 부족한 만큼 반복 (Looping)
            # 예: 걷는 동작은 반복되어도 자연스럽고, 폰 보는 동작도 유지되는 것이 자연스러움
            repeats = (target_len // current_len) + 1
            extended = curr_part.repeat(1, repeats)
            
            # 정확히 target_len에 맞춰 자르기
            extended = extended[:, :target_len]
            index_tgt_extended.append(extended)
        
        index_tgt = index_tgt_extended
    else:
        print("✅ Motion length is sufficient.")

    # 5. 디코딩 및 저장 (기존 코드와 동일)
    parts_pred_pose = ParCo_vqvae.forward_decoder(index_tgt)
    pred_pose = parts2whole(parts_pred_pose)
    
    # (선택) 스무딩
    # ... (기존 스무딩 로직 사용 가능)

    # 포맷 변환 및 저장
    mean = torch.from_numpy(np.load('./checkpoints/t2m/VQVAEV3_CB1024_CMT_H1024_NRES3/meta/mean.npy')).cuda()
    std = torch.from_numpy(np.load('./checkpoints/t2m/VQVAEV3_CB1024_CMT_H1024_NRES3/meta/std.npy')).cuda()

    pred_xyz = recover_from_ric((pred_pose * std + mean).float(), 22)
    xyz = pred_xyz.reshape(1, -1, 22, 3)

    npy_save_dir = os.path.join(infer_out_dir, 'motion.npy')
    gif_save_dir = os.path.join(infer_out_dir, 'skeleton_viz.gif')
    np.save(npy_save_dir, xyz.detach().cpu().numpy())
    
    pose_vis = plot_3d.draw_to_batch(xyz.detach().cpu().numpy(), [input_text], [gif_save_dir])
    
    logger.info('Inference Done!')
    logger.info(f'Motion saved to: {npy_save_dir}')


else:  # 'testset'

    print('Start inference on text dataset ...')

    # Prepare test set
    w_vectorizer = WordVectorizer('./glove', 'our_vab')
    val_loader = dataset_TM_eval_bodypart.DATALoader(args.dataname, True, 32, w_vectorizer)
    dataset_opt_path = 'checkpoints/kit/Comp_v6_KLD005/opt.txt' if args.dataname == 'kit' else 'checkpoints/t2m/Comp_v6_KLD005/opt.txt'
    wrapper_opt = get_opt(dataset_opt_path, torch.device('cuda'))
    eval_wrapper = EvaluatorModelWrapper(wrapper_opt)

    eval_bodypart.evaluation_transformer_test_batch(
        infer_out_dir, val_loader, ParCo_vqvae, ParCo_transformer,
        logger, writer, 0, best_fid=1000, best_iter=0, best_div=100,
        best_top1=0, best_top2=0, best_top3=0, best_matching=100, best_multi=0,
        clip_model=clip_model, eval_wrapper=eval_wrapper,
        draw=False, savegif=False, save=False, savenpy=True,
        mmod_gen_times=1, skip_mmod=True)

    logger.info('Inference Done!')