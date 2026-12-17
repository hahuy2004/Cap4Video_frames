# Đánh giá Cap4Video + IGSA trên MSRVTT

IGSA chỉ chạy lúc inference, không cần train lại và không đổi auxiliary captions.
Hiện lối eval mới hỗ trợ MSRVTT 1K-A với JSON `video_id -> {gt, titles}` của Cap4Video.
Không sửa luồng train cũ trong `train_video.py` / `train_titles.py`.

## Chuẩn bị

- Môi trường chạy được Cap4Video và một GPU CUDA.
  Các dependency bổ sung theo README gốc:
  `pip install ftfy regex tqdm opencv-python boto3 requests pandas transformers`.
- CLIP `ViT-B-32.pt` trong `modules/` theo README gốc.
- **Hai checkpoint đã train**: nhánh `video/` và nhánh `titles/`.
  Dùng model state_dict, không dùng `pytorch_opt.bin.*`.
  Nhánh video có thể dùng `pytorch_best_model`; nhánh titles cần chọn
  `pytorch_model.bin.<epoch>` từ log training vì code gốc không lưu best model của nhánh này.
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
  --titles_model /content/ckpts/MSRVTT/titles/pytorch_model.bin.4 \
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

Đây là cấu hình tương ứng `co_train_msrvtt.sh` gốc.
Nếu checkpoint của bạn dùng cấu hình khác, phải đổi các tham số tương ứng
(backbone, sim_header, interaction, text_pool_type, wti_arch, số layer, …).
`--sim_header` / `--interaction` áp dụng cho nhánh video;
`--titles_sim_header` / `--titles_interaction` áp dụng cho nhánh titles.
Các tham số còn lại dùng chung hai nhánh.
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
TITLES_CKPT=/content/ckpts/MSRVTT/titles/pytorch_model.bin.4 \
bash eval_msrvtt_igsa.sh
```

## Baseline và kết quả

Để chạy baseline, dùng cùng lệnh Python nhưng bỏ **ba dòng IGSA cuối**
và đổi `--output_dir outputs/msrvtt_baseline`. Với script:

```bash
AUG_JSON_PATH="" OUTPUT_DIR=outputs/msrvtt_baseline bash eval_msrvtt_igsa.sh
```

Khi có augmentation, code cũng báo `Original-query baseline` từ chính các điểm
query gốc đã tính, để so sánh với IGSA bằng cùng checkpoint và cùng gallery.

Trong `--output_dir`:

- `eval.log`: metric T2V/V2T từng nhánh, fusion và baseline.
- `metrics.json`: metric, tham số, thứ tự video và các query thực sự được dùng.
- `msrvtt_video_raw.npy`, `msrvtt_titles_raw.npy`: `(N*(k+1), N)`, query-major.
- `msrvtt_video_matrix.npy`, `msrvtt_titles_matrix.npy`: `(N, N)` sau aggregation.
- `msrvtt_fusion_matrix.npy`: điểm cuối cùng dùng để báo kết quả.
- `msrvtt_original_fusion_matrix.npy`: baseline query gốc, khi bật IGSA.

Các file mới nằm trong output riêng, không ghi đè `sim_matrix/*.npy` cũ.
Xem metric **fusion** để lấy kết quả Cap4Video đầy đủ.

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
