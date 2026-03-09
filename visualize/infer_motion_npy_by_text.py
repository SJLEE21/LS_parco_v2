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
# 1. 인자 설정 부분 수정
parser.add_argument('--input-path', type=str, help='Path to .txt file containing multiple texts') # 추가
parser.add_argument('--num-generate', type=int, default=1, help='Number of motions to generate per text') # 추가

test_args = parser.parse_args()

# 2. 입력 텍스트 리스트 준비
input_texts = []
if test_args.input_path:
    with open(test_args.input_path, 'r', encoding='utf-8') as f:
        input_texts = [line.strip() for line in f.readlines() if line.strip()]
elif test_args.input_text:
    input_texts = [test_args.input_text]
    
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

# Pick output directory.
outdir = 'output/visualize'
os.makedirs(outdir, exist_ok=True)

# 이번 실행(run) 루트 폴더 (텍스트 여러 개를 한 번에 담음)
run_stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
run_root_dir = os.path.join(outdir, f"{run_stamp}-batch")
os.makedirs(run_root_dir, exist_ok=False)

print("Run root dir:", run_root_dir)

# logger/writer도 run_root_dir 기준으로 1번만
test_args.infer_out_dir = run_root_dir
logger = utils_model.get_logger(run_root_dir)
writer = SummaryWriter(run_root_dir)
logger.info(json.dumps(vars(test_args), indent=4, sort_keys=True))

# save the config
test_args.args_save_dir = os.path.join(run_root_dir, 'infer_config.json')
with open(test_args.args_save_dir, 'wt') as f:
    json.dump(vars(test_args), f, indent=4)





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
    print('Start inference given user input text(s)...')
    from dataset.dataset_VQ_bodypart import whole2parts, parts2whole

    for text_idx, input_text in enumerate(input_texts):
        # 텍스트별 폴더
        text_out_dir = make_infer_out_dir(run_root_dir, input_text)
        os.makedirs(text_out_dir, exist_ok=True)

        print(f"\n[{text_idx+1}/{len(input_texts)}] {input_text}")
        print(" ->", text_out_dir)

        for gen_idx in range(test_args.num_generate):
            print(f"   Generating {gen_idx+1}/{test_args.num_generate}")

            # (옵션) fixed_seed 안 쓰면 샘플 다양화
            if not fixed_seed:
                torch.manual_seed(torch.randint(0, 10000, (1,)).item())

            # CLIP
            text_token = clip.tokenize([input_text], truncate=True).cuda()
            feat = clip_model.encode_text(text_token).float()

            # sample
            index_motion = ParCo_transformer.sample(feat, True)

            # decode
            parts_pred_pose = ParCo_vqvae.forward_decoder(index_motion)
            pred_pose = parts2whole(parts_pred_pose)

            mean = torch.from_numpy(np.load('./checkpoints/t2m/VQVAEV3_CB1024_CMT_H1024_NRES3/meta/mean.npy')).cuda()
            std = torch.from_numpy(np.load('./checkpoints/t2m/VQVAEV3_CB1024_CMT_H1024_NRES3/meta/std.npy')).cuda()

            pred_xyz = recover_from_ric((pred_pose * std + mean).float(), 22)
            xyz = pred_xyz.reshape(1, -1, 22, 3)

            # ✅ 매칭 저장 이름
            npy_save_path = os.path.join(text_out_dir, f"motion_{gen_idx}.npy")
            gif_save_path = os.path.join(text_out_dir, f"skeleton_viz_{gen_idx}.gif")

            np.save(npy_save_path, xyz.detach().cpu().numpy())

            plot_3d.draw_to_batch(
                xyz.detach().cpu().numpy(),
                [input_text],
                [gif_save_path]
            )

            print(f"   Saved: {npy_save_path}")
            print(f"   Saved: {gif_save_path}")

    logger.info("Inference Done!")


else:  # 'testset'

    print('Start inference on text dataset ...')

    # Prepare test set
    w_vectorizer = WordVectorizer('./glove', 'our_vab')
    val_loader = dataset_TM_eval_bodypart.DATALoader(args.dataname, True, 32, w_vectorizer)
    dataset_opt_path = 'checkpoints/kit/Comp_v6_KLD005/opt.txt' if args.dataname == 'kit' else 'checkpoints/t2m/Comp_v6_KLD005/opt.txt'
    wrapper_opt = get_opt(dataset_opt_path, torch.device('cuda'))
    eval_wrapper = EvaluatorModelWrapper(wrapper_opt)

    eval_bodypart.evaluation_transformer_test_batch(
        run_root_dir, val_loader, ParCo_vqvae, ParCo_transformer,
        logger, writer, 0, best_fid=1000, best_iter=0, best_div=100,
        best_top1=0, best_top2=0, best_top3=0, best_matching=100, best_multi=0,
        clip_model=clip_model, eval_wrapper=eval_wrapper,
        draw=False, savegif=False, save=False, savenpy=True,
        mmod_gen_times=1, skip_mmod=True)

    logger.info('Inference Done!')