import argparse

def get_args(description='CLIP4Clip on Retrieval Task', argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--do_pretrain", action='store_true', help="Whether to run training.")
    parser.add_argument("--do_train", action='store_true', help="Whether to run training.")
    parser.add_argument("--do_eval", action='store_true', help="Whether to run eval on the dev set.")
    parser.add_argument("--do_test", action='store_true', help="Whether to run test on the dev set.")

    parser.add_argument('--train_csv', type=str, default='data/.train.csv', help='')
    parser.add_argument('--val_csv', type=str, default='data/.val.csv', help='')
    parser.add_argument('--data_path', type=str, default='data/caption.pickle', help='data pickle file path')
    parser.add_argument('--features_path', type=str, default='data/videos_feature.pickle', help='feature path')

    parser.add_argument('--num_thread_reader', type=int, default=1, help='')
    parser.add_argument('--lr', type=float, default=0.0001, help='initial learning rate')
    parser.add_argument('--epochs', type=int, default=20, help='upper epoch limit')
    parser.add_argument('--batch_size', type=int, default=256, help='batch size')
    parser.add_argument('--batch_size_val', type=int, default=3500, help='batch size eval')
    parser.add_argument('--lr_decay', type=float, default=0.9, help='Learning rate exp epoch decay')
    parser.add_argument('--n_display', type=int, default=100, help='Information display frequence')
    parser.add_argument('--video_dim', type=int, default=1024, help='video feature dimension')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--max_words', type=int, default=20, help='')
    parser.add_argument('--max_frames', type=int, default=100, help='')
    parser.add_argument('--feature_framerate', type=int, default=1, help='')
    parser.add_argument('--margin', type=float, default=0.1, help='margin for loss')
    parser.add_argument('--hard_negative_rate', type=float, default=0.5, help='rate of intra negative sample')
    parser.add_argument('--negative_weighting', type=int, default=1, help='Weight the loss for intra negative')
    parser.add_argument('--n_pair', type=int, default=1, help='Num of pair to output from data loader')

    parser.add_argument("--output_dir", default=None, type=str, required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument("--cross_model", default="cross-base", type=str, required=False, help="Cross module")
    parser.add_argument("--init_model", default=None, type=str, required=False, help="Initial model.")
    parser.add_argument("--resume_model", default=None, type=str, required=False, help="Resume train model.")
    parser.add_argument("--do_lower_case", action='store_true', help="Set this flag if you are using an uncased model.")
    parser.add_argument("--warmup_proportion", default=0.1, type=float,
                        help="Proportion of training to perform linear learning rate warmup for. E.g., 0.1 = 10%% of training.")
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument('--n_gpu', type=int, default=1, help="Changed in the execute process.")

    parser.add_argument("--cache_dir", default="", type=str,
                        help="Where do you want to store the pre-trained models downloaded from s3")

    parser.add_argument('--fp16', action='store_true',
                        help="Whether to use 16-bit (mixed) precision (through NVIDIA apex) instead of 32-bit")
    parser.add_argument('--fp16_opt_level', type=str, default='O1',
                        help="For fp16: Apex AMP optimization level selected in ['O0', 'O1', 'O2', and 'O3']."
                             "See details at https://nvidia.github.io/apex/amp.html")

    parser.add_argument("--task_type", default="retrieval", type=str, help="Point the task `retrieval` to finetune.")
    parser.add_argument("--datatype", default="msrvtt", type=str, help="Point the dataset to finetune.")

    parser.add_argument("--world_size", default=0, type=int, help="distribted training")
    parser.add_argument("--local_rank", default=0, type=int, help="distribted training")
    parser.add_argument("--rank", default=0, type=int, help="distribted training")
    parser.add_argument('--coef_lr', type=float, default=1., help='coefficient for bert branch.')
    parser.add_argument('--use_mil', action='store_true', help="Whether use MIL as Miech et. al. (2020).")
    parser.add_argument('--sampled_use_mil', action='store_true', help="Whether MIL, has a high priority than use_mil.")

    parser.add_argument('--text_num_hidden_layers', type=int, default=12, help="Layer NO. of text.")
    parser.add_argument('--visual_num_hidden_layers', type=int, default=12, help="Layer NO. of visual.")
    parser.add_argument('--cross_num_hidden_layers', type=int, default=4, help="Layer NO. of cross.")

    parser.add_argument('--loose_type', action='store_true', help="Default using tight type for retrieval.")
    parser.add_argument('--expand_msrvtt_sentences', action='store_true', help="")

    parser.add_argument('--train_frame_order', type=int, default=0, choices=[0, 1, 2],
                        help="Frame order, 0: ordinary order; 1: reverse order; 2: random order.")
    parser.add_argument('--eval_frame_order', type=int, default=0, choices=[0, 1, 2],
                        help="Frame order, 0: ordinary order; 1: reverse order; 2: random order.")

    parser.add_argument('--freeze_layer_num', type=int, default=0, help="Layer NO. of CLIP need to freeze.")
    parser.add_argument('--slice_framepos', type=int, default=0, choices=[0, 1, 2],
                        help="0: cut from head frames; 1: cut from tail frames; 2: extract frames uniformly.")
    parser.add_argument('--linear_patch', type=str, default="2d", choices=["2d", "3d"],
                        help="linear projection of flattened patches.")
    parser.add_argument('--sim_header', type=str, default="meanP",
                        choices=["meanP", "seqLSTM", "seqTransf", "tightTransf", "seqTransf_topk"],
                        help="choice a similarity header.")

    parser.add_argument("--pretrained_clip_name", default="ViT-B/32", type=str, help="Choose a CLIP version")
    parser.add_argument("--strategy", default=2, type=int, help="Sampling strategies.")
    ### interaction
    parser.add_argument('--interaction', type=str, default='dp', help="interaction type for retrieval.")
    parser.add_argument('--wti_arch', type=int, default=2, help="select a architecture for weight branch")

    parser.add_argument('--text_pool_type', type=str, default='clip_top1')
    parser.add_argument("--k", default=1, type=int, help="topk caption.")
    parser.add_argument("--generate_images", default=None, type=str, help="generate images path")
    parser.add_argument("--freeze_text_encoder", action='store_true', help="whether freeze text encoder")
    parser.add_argument("--aug_json_path", default=None, help="Enable IGSA using query augmentation JSON.")
    parser.add_argument("--fqs_k", type=int, default=2, help="Augmented queries per original query.")
    parser.add_argument("--aggregation_strategy", type=int, default=1, choices=[1, 2, 3, 4],
                        help="1: weighted RRF, 2: mean, 3: majority vote, 4: max.")
    parser.add_argument("--video_model", default=None, help="Video branch checkpoint for direct evaluation.")
    parser.add_argument("--titles_model", default=None, help="Titles branch checkpoint for direct evaluation.")
    parser.add_argument("--titles_sim_header", default="meanP", choices=["meanP", "seqLSTM", "seqTransf"])
    parser.add_argument("--titles_interaction", default="dp", choices=["dp", "ti", "wti"])
    parser.add_argument("--checkpoint_config", default="auto", choices=["auto", "cli"],
                        help="auto: recover each branch configuration from metadata/weights; cli: strict CLI.")
    parser.add_argument("--video_cross_num_hidden_layers", type=int, default=None)
    parser.add_argument("--titles_cross_num_hidden_layers", type=int, default=None)
    parser.add_argument("--video_text_pool_type", default=None)
    parser.add_argument("--titles_text_pool_type", default=None)
    parser.add_argument("--select_best_titles", action="store_true",
                        help="Evaluate titles epoch checkpoints using original queries and export best model.")
    parser.add_argument("--reference_sim_dir", default=None,
                        help="Compare original scores against the sim_matrix directory saved during training.")
    parser.add_argument("--fusion_video_weight", type=float, default=0.73)
    args = parser.parse_args(argv)

    if args.sim_header == "tightTransf":
        args.loose_type = False

    # Check paramenters
    if args.gradient_accumulation_steps < 1:
        raise ValueError("Invalid gradient_accumulation_steps parameter: {}, should be >= 1".format(
            args.gradient_accumulation_steps))
    if not args.do_train and not args.do_eval and not args.do_test:
        raise ValueError("At least one of `do_train` or `do_eval` or 'do_test' must be True.")
    if args.aug_json_path is not None and args.fqs_k < 1:
        parser.error("--fqs_k must be >= 1 with --aug_json_path.")
    if args.do_train and args.aug_json_path is not None:
        parser.error("IGSA is inference-only. Run --do_eval with the trained checkpoints.")
    if not 0 <= args.fusion_video_weight <= 1:
        parser.error("--fusion_video_weight must be between 0 and 1.")

    args.batch_size = int(args.batch_size / args.gradient_accumulation_steps)

    return args




def main():
    args = get_args()
    if not args.do_train and (args.do_eval or args.do_test):
        from eval_retrieval import evaluate
        evaluate(args)
        return

    from sim_matrix.fusion_scores import fusion_scores
    from train_titles import train_titles
    from train_video import train_video
    import torch.distributed as dist

    video_best_weight = train_video(args)
    video_best_weight_list = [video_best_weight]
    print('before==',video_best_weight_list)
    dist.broadcast_object_list(video_best_weight_list, src=0)
    print('after===',video_best_weight_list)
    train_titles(args, video_best_weight_list[0])
    if dist.get_rank() == 0:
        fusion_scores()

if __name__ == "__main__":
    main()

