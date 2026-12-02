# Báo cáo Day 18

Mã số: 2A202603231
Link fork GitHub: https://github.com/tahanh68-arch/K5-L2L3-Lab-Day18-2A202603231-DinhTuanThanh-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): máy cá nhân Windows, NVIDIA GeForce RTX 4050 Laptop GPU 6 GB.
Môi trường: Python 3.12.16, Ultralytics 8.4.214, PyTorch 2.14.1+cu126; seed 0, batch 8, protocol 2. Chi tiết: [environment.txt](results/environment.txt).

## 1. Dữ liệu và rà nhãn

Đã rà trực quan 24 ảnh `test_real` và 30 ảnh `real_train` trên ảnh phóng to trước khi chạy các mô hình. Chỉ giữ hai lớp person và car; bỏ người đang đi xe đạp, xe buýt và các vật quá nhỏ theo quy tắc của lab. Box được đối chiếu với phần vật thể nhìn thấy; không lấy dự đoán của các lượt thử nghiệm để thay đổi nhãn sau khi train.

Lệnh `labels` ghi nhận tập so sánh **giữ 121, chỉnh 1, thêm 0, xóa 21**; còn **104 car và 18 person**. Tập train **giữ 142, chỉnh 0, thêm 4, xóa 35**; còn **135 car và 11 person**. Ở `r045.jpg` và `r050.jpg`, các box car trên phần nắp capo của xe gắn camera đã được xóa. Ở `r011.jpg` và `r018.jpg`, nhãn person của người đang đi xe đạp được bỏ. `r058.jpg` có ba người đi bộ bị thiếu và một box chỉ bao phần chân; đã thêm ba người và nới box còn lại. Do IoU giữa box cũ chỉ có phần chân và box mới thấp hơn 0,5, bộ đếm xếp lần nới này vào một box thêm và một box xóa, thay vì chỉnh.

Một trường hợp khó là phân biệt người đứng cạnh/đang đi xe với người đi bộ. Trong `r028.jpg`, người đang chạy qua đường được giữ là person; trong `r029.jpg`, người ngồi trên xe đạp được loại. Các vùng bị che và vùng tối vẫn có bất định, nên chất lượng nhãn còn là một giới hạn. Có thể đối chiếu [nhật ký sửa nhãn](results/label_review.csv), [ảnh soát test](results/test_labels.jpg) và [ảnh soát train](results/train_labels.jpg). Tập train có rất ít person so với car; lặp ảnh thật không tạo thêm các ví dụ người độc lập.

## 2. Baseline và domain gap

Hai baseline giữ nguyên cấu hình của lớp: YOLO26n pretrained, mục tiêu 400 batch theo lab, imgsz 480, freeze 10 và không augmentation. Mỗi lượt khởi tạo từ cùng trọng số pretrained, không nối tiếp trọng số của lượt trước. Lab đo trọng số `last.pt`. AP50 dưới đây tính bằng hàm chấm của lab trên cùng bộ nhãn đã chốt, không lấy mAP từ validation nội bộ trong log Ultralytics.

Domain gap (điểm AP50): 65.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.0 | 62.6 | 35.5 | 59.5 |
| synth_only | 32.2 | 37.2 | 27.1 | 97.5 |

Với `synth_only`, domain gap là 97.5 − 32.2 = **65.3 điểm AP50**. Mô hình học tốt miền mô phỏng nhưng chuyển sang ảnh thật kém. Trong [synth_only_misses.jpg](results/synth_only_misses.jpg), ảnh `r028.jpg` có chiếc SUV trắng sát mép phải, box (349,126,480,247), bị bỏ sót: không có dự đoán car confidence ≥ 0,25 đạt IoU ≥ 0,5 cho vật này. Đây là xe nhìn nghiêng và bị cắt ở mép ảnh; cảnh thật còn có bóng cây, ngược sáng và nhiều vật nhỏ/che khuất. Ảnh CARLA trong bộ dữ liệu có màu và bề mặt khá đều, thường lặp nền xe buýt và người đứng giữa đường. Các khác biệt này là giả thuyết giải thích lỗi, chưa phải kết luận nhân quả từ một ảnh. Khung đỏ chỉ vật bỏ sót, xanh chỉ vật tìm được, vàng là dự đoán.

## 3. Quá trình thử nghiệm

Đã chạy **sáu thử nghiệm ngoài hai baseline**, mỗi bước thay một yếu tố so với lượt liền trước. Giả thuyết được lưu trong `note` của từng JSON. Dùng `synth.night: 0` để chọn miền ban ngày gần ảnh thật hơn: có 224 ảnh đủ điều kiện trong 448 ảnh synthetic. Không lọc thêm rain/fog và không dùng danh sách loại thủ công. Seed 0 chọn cùng thứ tự xác định, nên 100 ảnh là tập con của 200 ảnh; danh sách thực tế ở `datasets/<tên>/train.txt`. Không dùng `test_real` để train, lấy màu hoặc cắt vật thể. Cả baseline lẫn thử nghiệm dùng cùng nhãn thật và cùng protocol; không sửa `scripts/lab.py`, baseline hay nhãn simulator, cũng không sửa `scripts/augment.py`.

| Thử nghiệm | Lượt ảnh thật | Synthetic gốc | Bản sao offline | Mục tiêu batch | AP50 thật | Chênh với real_only |
|---|---:|---:|---:|---:|---:|---:|
| mix200 | 30 | 200 | 0 | 400 | 51.9 | +2.9 |
| mix100 | 30 | 100 | 0 | 400 | 48.5 | -0.5 |
| mix100_flip | 30 | 100 | 0 | 400 | 50.6 | +1.6 |
| mix100_fda | 30 | 100 | 100 | 400 | 54.1 | +5.1 |
| mix100_fda_real3 | 90 | 100 | 100 | 400 | 47.8 | -1.2 |
| mix100_fda_real3_800 | 90 | 100 | 100 | 800 | 54.4 | +5.4 |

**Lượt 1 — mix200.** Giả thuyết là bổ sung synthetic ban ngày giúp giảm thiếu dữ liệu. Thêm 200 ảnh vào 30 ảnh thật, chưa bật augmentation. AP50 đạt 51.9, +2.9 điểm so với baseline; car đạt 69.6, person 34.3. [Ảnh batch](results/mix200_batch.jpg) cho thấy person và car vẫn nhận ra, box bám vật thể; xe buýt là nền, không được gán thành car. Synthetic chiếm 200/230 lượt ảnh nên lượt sau giảm số ảnh để kiểm tra tỷ lệ trộn.

**Lượt 2 — mix100.** Chỉ giảm synthetic từ 200 xuống 100. AP50 là 48.5, thay đổi -3.4 điểm so với mix200. Giả thuyết ít synthetic sẽ tốt hơn không được ủng hộ trong lượt seed 0 này. [Batch mix100](results/mix100_batch.jpg) có cả `r059.jpg`, `r046.jpg` và ảnh mô phỏng, không có biến dạng hình học. Tiếp theo giữ 100 ảnh để đo riêng tác động của lật ngang.

**Lượt 3 — mix100_flip.** Chỉ thêm `fliplr: 0.5`, một augmentation đơn giản. AP50 đạt 50.6, +2.1 so với mix100; car tăng từ 64.3 lên 71.1, trong khi person giảm từ 32.8 xuống 30.1. Trong [batch lật ngang](results/mix100_flip_batch.jpg), ảnh `r046.jpg` và một số ảnh synthetic được đảo trái/phải cùng box, vật thể không bị mất do crop. Vì lợi ích chưa đều giữa hai lớp, lượt sau thử đổi phong cách màu.

**Lượt 4 — mix100_fda.** Giữ fliplr, thêm một bản sao FDA cho mỗi ảnh synthetic (`copies: 1`, `apply_to: synth`, `style: fda`). Màu tham chiếu chỉ đến từ 30 ảnh train thật. Tổng danh sách là 30 thật + 100 synthetic gốc + 100 bản sao. AP50 đạt 54.1, +3.5 điểm so với lật ngang; person đạt 37.2. [Ảnh trước/sau](results/mix100_fda_augmented.jpg) và [batch thực tế](results/mix100_fda_batch.jpg) cho thấy hình người/xe vẫn nhận ra và tọa độ box không đổi do FDA không thay hình học. Tuy nhiên có vệt sáng tối và màu xanh/tím khá mạnh, chẳng hạn `train-s-04-0021_c1.jpg` trong batch. Vì vậy kết quả được đo trực tiếp, không coi hình trông khác màu là bằng chứng tự động đã giảm gap. Lượt này đồng thời tăng số bản sao và trọng số synthetic, nên chưa tách riêng hoàn toàn lợi ích đổi màu khỏi lợi ích tăng số mẫu. Tiếp theo tăng tỷ trọng ảnh thật.

**Lượt 5 — mix100_fda_real3.** Chỉ đổi `real` từ 1 thành 3: 90 lượt từ cùng 30 ảnh thật, vẫn 100 ảnh synthetic và 100 bản sao FDA. AP50 là 47.8, -6.3 so với FDA ban đầu. [Batch](results/mix100_fda_real3_batch.jpg) có các ảnh thật `r046.jpg`, `r052.jpg`, `r075.jpg`, `r047.jpg` và ảnh FDA, với box vẫn hợp lệ. Tăng lặp không bổ sung đa dạng cho 11 person thật, nên không thể mặc định cân bằng số lượt sẽ cải thiện. Lượt sau kiểm tra liệu tăng thời lượng học có thay đổi kết quả này hay không.

**Lượt 6 — mix100_fda_real3_800.** Giữ toàn bộ cấu hình lượt 5 và chỉ tăng mục tiêu từ 400 lên 800 batch. AP50 đạt 54.4, tăng 6.6 điểm so với 400 batch. Số epoch thực tế là 22; box loss từ 1.5024 ở epoch đầu xuống 0.4132 ở epoch cuối. Đây là kiểm tra có thêm thời lượng, không phải bảo đảm đã hội tụ tối ưu. Quyết định cuối dựa trên AP50 ảnh thật của tất cả các lượt, không chọn theo loss nhỏ nhất.

Lịch sử số epoch: `real_only`: 100; `synth_only`: 8; `mix200`: 14; `mix100`: 24; `mix100_flip`: 24; `mix100_fda`: 14; `mix100_fda_real3`: 11; `mix100_fda_real3_800`: 22. `iterations` là mục tiêu số batch của lab; do làm tròn lên số epoch, số batch đưa qua vòng train là real_only: 400; synth_only: 448; mix200: 406; mix100: 408; mix100_flip: 408; mix100_fda: 406; mix100_fda_real3: 407; mix100_fda_real3_800: 814. Warmup nhắm 3% mục tiêu batch, freeze 10 giữ tầng 0–9 trong suốt mỗi lượt. Không có giai đoạn train từ đầu trước fine-tune. [training_loss.png](results/training_loss.png), các `*_loss.csv` và [convergence.csv](results/convergence.csv) lưu bằng chứng về xu hướng loss; giảm loss train không tự chứng minh tổng quát hóa tốt hơn. Validation nội bộ chỉ dùng một batch lấy từ dữ liệu train và phần lớn epoch không chạy val, nên không dùng các cột mAP bằng 0 trong CSV để diễn giải thành chất lượng trên tập độc lập.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.0 | 62.6 | 35.5 | 53.3 | 69.9 | 59.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.2 | 37.2 | 27.1 | 28.7 | 76.1 | 97.5 |
| mix100_fda_real3_800 | 90+100+100 | 800 | 480 | 10 | 54.4 | 62.3 | 46.5 | 54.1 | 73.3 | 99.8 |
| mix100_fda | 30+100+100 | 400 | 480 | 10 | 54.1 | 70.9 | 37.2 | 55.7 | 79.1 | 99.8 |
| mix200 | 30+200+0 | 400 | 480 | 10 | 51.9 | 69.6 | 34.3 | 54.9 | 71.3 | 99.5 |
| mix100_flip | 30+100+0 | 400 | 480 | 10 | 50.6 | 71.1 | 30.1 | 55.7 | 74.7 | 99.3 |
| mix100 | 30+100+0 | 400 | 480 | 10 | 48.5 | 64.3 | 32.8 | 52.5 | 73.6 | 99.8 |
| mix100_fda_real3 | 90+100+100 | 400 | 480 | 10 | 47.8 | 67.4 | 28.2 | 52.5 | 72.7 | 99.8 |

Cấu hình đã chọn: **mix100_fda_real3_800** — [JSON cấu hình](experiments/mix100_fda_real3_800.json). AP50 trên 24 ảnh thật là **54.4**, so với `real_only` **49.0**, chênh lệch **+5.4 điểm AP50**. AP50 car là 62.3, person là 46.5; AP50 synthetic 99.8. Xem [ảnh bỏ sót của cấu hình chọn](results/mix100_fda_real3_800_misses.jpg) và [biểu đồ AP50](results/ap50_comparison.png). Trọng số local tương ứng ở `work/runs/mix100_fda_real3_800/weights/last.pt`, được giữ ngoài phần nộp Git. Chọn theo AP50 thật, không theo AP50 synthetic gần 100.

So với baseline, person tăng 11,0 điểm AP50 nhưng car giảm 0,3 điểm. Cấu hình chọn chỉ cao hơn `mix100_fda` 400 batch 0,3 điểm AP50 chung; chưa có bằng chứng thống kê để kết luận hai cấu hình khác nhau rõ ràng. Trong ảnh bỏ sót của cấu hình chọn, `r028.jpg` đã tìm được xe trắng sát mép phải nhưng nhiều người và xe nhỏ vẫn bị bỏ sót. Do đó kết quả là cải thiện có đánh đổi, không phải đã xử lý hết domain gap.

Ở cấu hình chọn, box loss đầu/cuối là 1.5024/0.4132, cls loss là 1.2494/0.2226, sau 22 epoch. Điều này cho thấy loss train giảm nhưng không đủ để khẳng định hội tụ toàn cục hoặc không overfit. Các kết quả tăng/giảm do tỷ lệ trộn và thời lượng học được giữ đầy đủ trong bảng. Một cấu hình phức tạp hơn hoặc chạy lâu hơn không được tự động coi là tốt hơn.

Giới hạn chính là chỉ có 24 ảnh thật và 18 person để so sánh; cùng tập này được dùng nhiều lần để chọn cấu hình nên có nguy cơ chọn quá khớp tập so sánh. Chỉ chạy một seed, chưa ước lượng độ biến thiên, và nhãn vẫn có thể còn sai ở vật nhỏ/tối/che khuất. Tập train chỉ có 30 ảnh thật với 11 person; 90 lượt lặp không phải 90 ảnh độc lập. Chưa có kết quả trên tập chấm riêng của Coach, nên mức cải thiện ở đây không bảo đảm đạt ngưỡng 15 điểm trên tập đó. Bước xác nhận tiếp theo là giữ nguyên cấu hình đã chọn và đánh giá trên tập riêng, không tiếp tục chỉnh theo ảnh chấm.

Để tái lập tại gốc repo, dùng môi trường đã cài requirements và PyTorch CUDA, chạy `python scripts/lab.py labels`, `python scripts/run_experiments.py`, `python scripts/plot_training.py`, rồi `python scripts/lab.py check`. Mỗi lần chạy cùng tên sẽ ghi đè kết quả. Các tệp dự đoán trên cả hai miền, danh sách ảnh train, ảnh batch và ảnh trước/sau FDA đã được giữ cùng bài nộp; trọng số và thư mục work không đưa vào Git.
