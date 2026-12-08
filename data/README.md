# Dữ liệu

Repository không phân phối dữ liệu SisFall gốc, temporal annotation hoặc tensor đã xử lý. Tải dữ liệu và kiểm tra điều khoản sử dụng tại nguồn:

- SisFall: https://pmc.ncbi.nlm.nih.gov/articles/PMC5298771/
- Temporal annotation: https://bitbucket.org/unipv_cvmlab/sisfalltemporallyannotated/src/master/

Đặt thư mục đúng theo cấu trúc mà `src/fall_detection_data.py` yêu cầu:

```text
SisFall_dataset/SisFall_dataset/SA01/...
SisFall_enhanced/SisFall_temporally_annotated/SA01/...
```

Các thư mục này và `data/processed/` được gitignore. Tham khảo [pipeline](../docs/01_du_lieu_pipeline.md) để chuẩn bị dữ liệu.
