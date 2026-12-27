# Độ cứng của giá kiều hối

Khóa luận tốt nghiệp: *Độ cứng của giá kiều hối: tần suất đổi phí, vai trò của kênh số và bài toán chọn dịch vụ khảo sát lại.*

**Đọc bài:** [bản PDF](1_khoa_luan/1_Khoa_luan_do_cung_gia.pdf) · [bản Word](1_khoa_luan/2_Khoa_luan_do_cung_gia.docx)

## Câu hỏi và kết quả chính

Bài ghép cùng một dịch vụ chuyển tiền qua các quý liền nhau trong bộ dữ liệu Remittance Prices Worldwide của World Bank: 150.190 cặp quan sát của 626 hãng, từ giữa năm 2016 đến quý 1/2025.

| Câu hỏi | Kết quả |
|---|---|
| 1. Hãng đổi phí thường xuyên đến đâu? | 13,9%, 24,6% và 22,5% dịch vụ đổi phí mỗi quý ở ba giai đoạn thu thập dữ liệu, mỗi lần khoảng 20%. Bỏ các thay đổi tạm thời thì còn 9–15% |
| 2. Kênh số có đổi phí khác quầy không? | Chưa kết luận được. Phép so gộp cho −4,8 điểm %, nhưng mỗi hãng tính một phiếu thì chỉ còn −2,1 (CI −5,2 đến 0,9). Chênh lệch gộp chỉ có khi hai kênh được khảo sát khác ngày |
| 3. Hãng phản ứng với tỷ giá thế nào? | Tỷ giá cho khách theo sát thị trường, còn phí hầu như không phản ứng |
| 4. Có đoán được dịch vụ sắp đổi phí không? | Có, nhưng học máy chỉ hơn một quy tắc đơn giản rất ít. Cứ ưu tiên khảo sát nơi hay đổi phí thì kém khảo sát xoay vòng; phải tính cả thời gian chờ và độ lớn của sai sót thì mới tốt hơn |

Kết quả là mô tả, không chứng minh quan hệ nhân quả.

## Cấu trúc

```
1_khoa_luan/     1  bài PDF
                 2  bài Word
                 3  bảng đối chiếu 90 ý trích với câu gốc
2_du_lieu/       1  cách tải file Excel của World Bank
3_code/
  1_notebook/    0 đến 8: notebook, có sẵn đầu ra
  2_python/      0 đến 8: cùng code ở dạng .py
                 9: các hàm dùng chung, các notebook nạp từ đây
  3_chay_tat_ca.py   chạy lại tất cả bằng một lệnh
4_ket_qua/
  1_bang/        135 bảng CSV
  2_hinh/        14 hình, đánh số theo số hình trong bài
5_kiem_tra/      1  chương trình tính lại độc lập bằng SQL
                 2  bảng đối chiếu, 69/69 khớp
```

| Notebook | Nội dung | Bảng tạo ra |
|---|---|---|
| `0_do_cung_gia` | Phân tích chính: dựng dữ liệu, bốn câu hỏi nghiên cứu, hình | 01 đến 46, 90 |
| `1_phan_bien` | Kiểm tra độ vững: định nghĩa mẫu, thuế, tỷ giá của ECB, mô phỏng khảo sát | 50 đến 66 |
| `2_phan_bien_2` | Ba giai đoạn dữ liệu, mô phỏng nhiều lượt | 70 đến 79 |
| `3_phan_bien_3` | Phí tham chiếu, đối thủ, ngày khảo sát | 80 đến 89 |
| `4_phan_bien_4` | Tách quầy thành đại lý và ngân hàng | 91 |
| `5_phan_bien_5` | Hiệu giữa các nhóm, mất mẫu, chênh lệch tỷ giá theo ngày | 92 đến 94 |
| `6_phan_bien_6` | Mô hình trong mô phỏng khảo sát nhiều kỳ | 95 đến 95f |
| `7_phan_bien_7` | So tổng chi phí hai kênh theo nhóm hãng | 96, 97 |
| `8_phan_bien_8` | Đổi định nghĩa dịch vụ, ngưỡng, cửa sổ phí tham chiếu; bỏ từng hãng; đối chiếu với phí Wise công bố | 98a đến 98j |

Khi bài viết "file 60", đó là bảng có tên bắt đầu bằng `60` trong `4_ket_qua/1_bang/`. Phụ lục E của bài gọi notebook theo tên chưa có số thứ tự, ví dụ `phan_bien_2.ipynb` là `2_phan_bien_2.ipynb` ở đây, và `chung.py` là `9_chung.py`.

## Chạy lại

1. Cài Python 3.13, rồi `pip install -r requirements.txt`.
2. Tải dữ liệu theo [hướng dẫn](2_du_lieu/1_tai_du_lieu.md).
3. Chạy `python 3_code/3_chay_tat_ca.py`. Mất khoảng 10 đến 20 phút trên máy 4 nhân; máy có từ 16 GB bộ nhớ thì thêm `--song_song 3` cho nhanh hơn.
   Cũng có thể mở từng notebook trong `3_code/1_notebook/` và chạy theo thứ tự 0 đến 8.
4. Kiểm tra lại: `cd 5_kiem_tra && python 1_tinh_lai_doc_lap.py`.

Kết quả được ghi đè vào `4_ket_qua/`. File tạm nằm ở `3_code/tam/` và không đưa lên GitHub.

## Nguồn dữ liệu

World Bank, *Remittance Prices Worldwide*, giấy phép CC BY 4.0.
