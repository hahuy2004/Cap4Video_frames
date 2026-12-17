# Đánh giá Cap4Video + IGSA trên MSRVTT

IGSA chỉ chạy lúc inference, không cần train lại và không đổi auxiliary captions.
Hiện lối eval mới hỗ trợ MSRVTT 1K-A với JSON `video_id -> {gt, titles}` của Cap4Video.
Luồng train nay lưu best model cho **cả Video và Titles**, ngay khi original-query
T2V R@1 cải thiện (giữ quy tắc chọn best của code gốc).
Mỗi checkpoint có thêm file `.json` lưu cấu hình và nguồn checkpoint.

## Chuẩn bị

- Môi trường chạy được Cap4Video và một GPU CUDA.
  Các dependency bổ sung theo README gốc:
  `pip install ftfy regex tqdm opencv-python boto3 requests pandas transformers`.
- CLIP `ViT-B-32.pt` trong `modules/` theo README gốc.
- **Hai checkpoint đã train**: nhánh `video/` và nhánh `titles/`.
  Dùng model state_dict, không dùng `pytorch_opt.bin.*`.
  Hai nhánh đều có thể dùng `pytorch_best_model`.
  Nếu training cũ chưa lưu best Titles, dùng epoch tốt nhất theo log, hoặc thêm
  `--select_best_titles` để chấm lại các file epoch và tạo best mà không train lại.
- Frames trong `video_extract_frames_30fps/<video_id>/frame_001.jpg`, …
  Code đọc frames sẵn có của repo, **không nhận trực tiếp thư mục MP4**.
- `MSRVTT_JSFUSION_test_titles.json` là annotation eval của Cap4Video.
  Dù tên flag là `--val_csv`, giá trị phải là **JSON có gt/titles**, không phải CSV của MUSE.
- JSON augmentation cùng định dạng với MUSE:

```json
{
  "video9770": {
    "cap_1": {
      "original": "a person is connecting something to system",
      "augment": ["query bổ sung 1", "query bổ sung 2"]
    }
  }
}
```

Với `--fqs_k 6`, mỗi query phải có ít nhất 6 chuỗi `augment` hợp lệ.
`original` phải khớp chính xác `gt` của annotation Cap4Video.
Hỗ trợ cả định dạng `video_id -> [augment_1, ...]` (người dùng phải bảo đảm đúng query).
Thiếu file, thiếu query, sai query hoặc thiếu biến thể sẽ báo lỗi;
không âm thầm lấy caption khác hoặc lặp query gốc để lấp chỗ trống.
Chỉ lấy k biến thể đầu tiên theo thứ tự trong JSON.

## Chạy trực tiếp (Bash / Colab)

Chạy từ thư mục gốc `1_Cap4Video` hoặc thư mục clone Cap4Video trên Colab.
Đổi các đường dẫn checkpoint và frames thành vị trí thực tế.

```bash
python eval_retrieval.py \
  --do_eval --datatype msrvtt \
  --val_csv datasets/MSRVTT/msrvtt_data/MSRVTT_JSFUSION_test_titles.json \
  --features_path /content/MSRVTT/video_extract_frames_30fps \
  --video_model /content/ckpts/MSRVTT/video/pytorch_best_model \
  --titles_model /content/ckpts/MSRVTT/titles/pytorch_best_model \
  --checkpoint_config auto \
  --output_dir outputs/msrvtt_igsa_k6 \
  --pretrained_clip_name ViT-B/32 \
  --max_words 32 --max_frames 12 --batch_size_val 16 \
  --num_thread_reader 2 --slice_framepos 2 \
  --loose_type --linear_patch 2d \
  --sim_header seqTransf --interaction wti \
  --titles_sim_header meanP --titles_interaction dp \
  --text_pool_type transf_avg \
  --aug_json_path /content/CLIPKG4Vid_Mamba/datasets/MSRVTT/msrvtt_data/MSRVTT_query_augmentation_haveKG_k_6_captions.json \
  --fqs_k 6 \
  --aggregation_strategy 1
```

`--checkpoint_config auto` là mặc định: khôi phục cấu hình riêng cho từng nhánh
từ file `.json` đi kèm. Với checkpoint cũ không có metadata, đọc số layer,
sim_header, kiến trúc WTI, backbone B/16 hoặc B/32 và pooling transformer từ weights.
Ví dụ Video có 4 layer sẽ dùng đủ 4 dù CLI đang ghi `--cross_num_hidden_layers 2`.
Tất cả weights được nạp **strict**: sai shape, thiếu hoặc dư layer đều báo lỗi,
không âm thầm bỏ layer hoặc dùng weights khởi tạo ngẫu nhiên.

Một số lựa chọn không có tham số (ví dụ `dp`/`ti`, `avg`/`clip_top1`) không thể suy
ra hoàn toàn từ checkpoint cũ; cần truyền đúng cấu hình train và kiểm tra log
`resolved configuration`. Preprocessing của checkpoint cũ cũng vẫn phải khớp train.
Không có bảo đảm khôi phục được kết quả cũ chỉ từ weights nếu annotation, frames,
thứ tự gallery hoặc sampling đã thay đổi.

`--checkpoint_config cli` tắt tự khôi phục cấu hình; vẫn nạp weights strict.
`--sim_header` / `--interaction` áp dụng cho nhánh video;
`--titles_sim_header` / `--titles_interaction` áp dụng cho nhánh titles.
Có thể chỉ định riêng `--video_cross_num_hidden_layers`, `--titles_cross_num_hidden_layers`,
`--video_text_pool_type`, `--titles_text_pool_type`. Trong chế độ auto, cấu hình
nhận diện được từ checkpoint/metadata được ưu tiên hơn các flag này.
Giảm `--batch_size_val` xuống 4 hoặc 8 nếu thiếu VRAM.

Cũng có thể thay `eval_retrieval.py` bằng `train.py`: với `--do_eval` hoặc
`--do_test` và không có `--do_train`, nó chuyển sang cùng lối eval trực tiếp.
Không dùng các lệnh `--do_test` cũ trong `train_video.py` / `train_titles.py`
(vẫn chứa đường dẫn placeholder `xxxxxx`).
Không cần `torch.distributed.launch`, `torchrun`, `--world_size`,
`--train_csv`, `--data_path` hay `--epochs` khi chạy eval mới.
`--init_model` có thể thay `--video_model`, nhưng vẫn cần `--titles_model`.

Hoặc dùng script đã tạo:

```bash
DATA_PATH=/content/MSRVTT \
VIDEO_CKPT=/content/ckpts/MSRVTT/video/pytorch_best_model \
TITLES_CKPT=/content/ckpts/MSRVTT/titles/pytorch_best_model \
bash eval_msrvtt_igsa.sh
```

## Baseline và kết quả

Để chạy baseline, dùng cùng lệnh Python nhưng bỏ **ba dòng IGSA cuối**
và đổi `--output_dir outputs/msrvtt_baseline`. Với script:

```bash
AUG_JSON_PATH="" OUTPUT_DIR=outputs/msrvtt_baseline bash eval_msrvtt_igsa.sh
```

Code luôn báo baseline gốc từng nhánh và fusion. Query gốc được encode bằng cùng
`get_text_video_title_output` và cùng thứ tự gọi như eval trong `do_train`.
Các biến thể được encode/scoring riêng với cùng batch size B, không flatten thành
B*(k+1). Bật IGSA không đổi batch size hay thứ tự tính điểm query gốc.

Trong `--output_dir`:

- `eval.log`: metric T2V/V2T từng nhánh, fusion và baseline.
- `metrics.json`: metric, cấu hình đã resolve của từng nhánh, thứ tự video và query.
  `metrics` giữ **đúng metric legacy của do_train**, kể cả cách xử lý ties cũ;
  `metrics_one_rank` là metric riêng với đúng một rank/query, ties theo thứ tự candidate.
  Không so kết quả giữa hai protocol như thể chúng giống nhau.
  Log cảnh báo nếu metric legacy đếm nhiều rank cho một query.
- `msrvtt_video_raw.npy`, `msrvtt_titles_raw.npy`: `(N*(k+1), N)`, query-major.
- `msrvtt_video_matrix.npy`, `msrvtt_titles_matrix.npy`: `(N, N)` sau aggregation.
- `msrvtt_fusion_matrix.npy`: điểm cuối cùng dùng để báo kết quả.
- `msrvtt_original_fusion_matrix.npy`: baseline fusion query gốc.
- `msrvtt_video_original_matrix.npy`, `msrvtt_titles_original_matrix.npy`: baseline từng nhánh.

Các file mới nằm trong output riêng, không ghi đè `sim_matrix/*.npy` cũ.
Xem metric **fusion** để lấy kết quả Cap4Video đầy đủ.

## Tái lập kết quả lúc do_train trước khi dùng IGSA

Với checkpoint Titles cũ chỉ có `pytorch_model.bin.0`, ..., `.4`:

1. Dùng `--titles_model` trỏ tới `titles/pytorch_best_model` và thêm
   **`--select_best_titles`** một lần.
2. Code chấm lại từng epoch bằng **query gốc, metric legacy T2V R@1**, không dùng
   augmentation để chọn model. Quy tắc hòa điểm chọn epoch sau giống lúc train.
3. Xuất `titles/pytorch_best_model` và `.json` cạnh các checkpoint epoch.
   Flag này cho phép ghi đè file best tại vị trí đó; không sửa các file epoch.
   Chỉ chọn trong các epoch còn có trên đĩa. Việc chọn dùng annotation `--val_csv`
   hiện tại, tức cùng protocol chọn checkpoint của do_train; đây không phải một
   đánh giá test độc lập nếu bạn chọn best trên chính test set.
4. Sau đó bỏ `--select_best_titles` cho các lần eval tiếp theo.

Để so sánh với hai ma trận `.npy` cũ do training xuất ra, thêm:

```bash
--reference_sim_dir ./sim_matrix
```

Chỉ dùng nếu các file ở đó thực sự thuộc đúng hai checkpoint và cùng thứ tự
annotation đang eval. Code không ghi đè file tham chiếu, xuất `train_parity.json`
với max/mean chênh lệch điểm và số query đổi top-1.
Nếu baseline vẫn khác, kiểm tra checkpoint nguồn, hash annotation, frames,
preprocessing và cấu hình đã resolve; không thay trọng số để ép đạt R@1 cũ.

Các tests parity dùng model Cap4Video thật với CLIP thu nhỏ/weights ngẫu nhiên,
đối chiếu trực tiếp với `_run_on_single_gpu` trong `train_video.py` và `train_titles.py`.
Đây không thay thế việc chạy lại checkpoint/dataset thực tế của bạn.

## Logic được chuyển từ MUSE

1. Mỗi mẫu có 1 query gốc + k query bổ sung; gallery vẫn chỉ có N video.
2. Hai nhánh dùng checkpoint riêng, encode query bằng text encoder của từng nhánh.
3. Aggregate riêng từng nhánh rồi fusion:
   `S_final = 0.73 * Agg(S_video) + 0.27 * Agg(S_titles)`.
   Có thể đổi trọng số bằng `--fusion_video_weight`.
4. Strategy 1 giữ đúng code đang thực thi ở MUSE:
   `w = [1, 0.5/1, 0.5/2, ..., 0.5/k]`,
   `RRF = sum_i w_i / (rank_i + 2)` với rank bắt đầu từ 0.
   **Không phải** trọng số cố định 0.4 trong docstring cũ của MUSE.
5. Strategy 2 = mean, 3 = top-1 vote + `1e-4 * original_score`, 4 = max.
6. Giữ fusion gốc của Cap4Video, không thêm z-score của MUSE.
   Không truyền file augmentation thì giữ raw scores của baseline, không áp RRF.

Các kiểm thử logic chạy bằng:

```bash
python -m unittest discover -s tests -v
```

Kiểm thử không cần checkpoint; để xác nhận R@1 thực tế vẫn cần chạy toàn bộ eval
với checkpoint và frames đúng cấu hình.
