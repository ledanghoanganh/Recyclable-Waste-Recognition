# Tài liệu tham khảo IEEE và citation map

Danh mục này phục vụ báo cáo nhận dạng rác thải tái chế. Cấu trúc Chương 1–7 lấy từ `docs/kehoach.md`; bản Word báo cáo chưa được tạo. Bảng dưới đây chỉ ra nơi cần đặt trích dẫn khi viết báo cáo. Số `[n]` phải thống nhất giữa nội dung và danh mục; nếu thứ tự xuất hiện đầu tiên thay đổi trong bản Word, hãy đánh lại số theo chuẩn IEEE.

Danh mục có **13 nguồn học thuật** ([1]–[13]) và **2 nguồn dữ liệu** ([14], [15]). Các số liệu, cấu hình và nhận xét về kết quả của nhóm phải dẫn tới bảng, hình hoặc quy trình thí nghiệm của chính dự án.

## Citation map theo chương và mục

| Chương / mục theo kế hoạch | Nội dung cần trích dẫn | Tài liệu |
| --- | --- | --- |
| Chương 1 — Giới thiệu đề tài | Bài toán phân loại một vật thể rác từ ảnh; bối cảnh TrashNet | [1] |
| Chương 2 — Biểu diễn ảnh, không gian màu và lọc nhiễu | Ảnh số, RGB/HSV/LAB, Gaussian/Median, histogram | [2] |
| Chương 2 — Tăng tương phản và phát hiện biên | CLAHE; thuật toán Canny | [3], [4] |
| Chương 2 — Đặc trưng thủ công và bộ phân loại | HOG cho ảnh rác, LBP; nguyên lý SVM và Random Forest | [5], [6], [7], [8] |
| Chương 2 — CNN và augmentation | Kiến trúc CNN/LeNet cho nhận dạng ảnh; tăng cường ảnh | [9], [10] |
| Chương 2 — Kiến trúc mạng, transfer learning và giải thích mô hình | ResNet, MobileNetV2; sử dụng mô hình tiền huấn luyện và Grad-CAM | [11], [12], [13] |
| Chương 3 — Nguồn dữ liệu và nhãn | Bài báo TrashNet; bản dữ liệu TrashNet trên Kaggle; nguồn ảnh organic bổ sung | [1], [14], [15] |
| Chương 3 — Tiền xử lý và chia dữ liệu | Cơ sở chọn augmentation; số ảnh, khử trùng lặp, chia train/validation/test lấy từ quy trình thực tế của nhóm | [10] và số liệu dự án |
| Chương 4 — Baseline cổ điển | Thiết kế HOG/LBP/Canny kết hợp SVM/Random Forest | [4], [5], [6], [7], [8] |
| Chương 4 — Mô hình chính và đề xuất cải tiến | Cơ sở chọn backbone, transfer learning, CLAHE và Grad-CAM | [3], [9], [10], [11], [12], [13] |
| Chương 5 — Thiết kế thí nghiệm và so sánh | Kỹ thuật so sánh theo công trình gốc; kết quả và ma trận nhầm lẫn từ thí nghiệm của nhóm | [3], [7], [8], [11], [12], [13] và số liệu dự án |
| Chương 5 — Phân tích lỗi và độ bền vững | Giải thích ảnh Grad-CAM, đánh giá ảnh thực tế; giới hạn dữ liệu nền trắng | [1], [13] và kết quả dự án |
| Chương 6 — Demo ứng dụng | Giải thích ảnh trung gian CLAHE, Canny và Grad-CAM khi trình bày chức năng tương ứng | [3], [4], [13] |
| Chương 7 — Kết luận và hướng phát triển | Đối chiếu hạn chế dataset và khả năng dùng mô hình gọn; kết luận hiệu năng dựa trên Chương 5 | [1], [12] và kết quả dự án |

**Nguồn dữ liệu thực tế:** [14] là bản TrashNet trên Kaggle dùng cho các lớp `paper`, `plastic`, `glass`, `metal`. [15] là *Waste Classification data*; nhóm lấy ảnh lớp `O` từ `DATASET/TEST/O` để bổ sung lớp `organic`, rồi đặt vào `data/raw/O`. `src/data_prep.py` chọn 410 ảnh hợp lệ, không trùng cho mỗi lớp và chia 70/15/15. Các link dataset chỉ chứng minh xuất xứ; số liệu cuối cùng cần đối chiếu với manifest của dự án.

## Danh mục tài liệu tham khảo

[1] M. Yang and G. Thung, “Classification of trash for recyclability status,” CS229 Project Rep., Stanford Univ., Stanford, CA, USA, 2016. [Online]. Available: [Stanford CS229](https://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf).

[2] R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., Global ed. Harlow, U.K.: Pearson, 2018. [Online]. Available: [PDF xem trước (103 trang)](https://api.pageplace.de/preview/DT0400.9781292223070_A37747583/preview-9781292223070_A37747583.pdf).

[3] G. F. C. Campos, S. M. Mastelini, G. J. Aguiar, R. G. Mantovani, L. F. de Melo, and S. Barbon Jr., “Machine learning hyperparameter selection for Contrast Limited Adaptive Histogram Equalization,” *EURASIP J. Image Video Process.*, vol. 2019, Art. no. 59, 2019, doi: 10.1186/s13640-019-0445-4. [Online]. Available: [Trang đọc toàn văn](https://link.springer.com/article/10.1186/s13640-019-0445-4).

[4] J. Canny, “A computational approach to edge detection,” *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. PAMI-8, no. 6, pp. 679–698, Nov. 1986, doi: 10.1109/TPAMI.1986.4767851. [Online]. Available: [PDF](https://web.eecs.utk.edu/~hqi/ece692/references/edge-Canny86.pdf).

[5] D. S. Notonegoro and D. I. Mulyana, “Support vector machine and histogram of oriented gradients-based classification system for waste type identification,” *J. Innov. Comput. Sci.*, vol. 4, no. 2, pp. 203–212, Nov. 2025, doi: 10.56347/jics.v4i2.315. [Online]. Available: [PDF](https://journal.kawanad.com/index.php/jics/article/download/315/249/1090).

[6] T. Ojala, M. Pietikäinen, and T. Mäenpää, “Multiresolution gray-scale and rotation invariant texture classification with local binary patterns,” *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 24, no. 7, pp. 971–987, Jul. 2002, doi: 10.1109/TPAMI.2002.1017623. [Online]. Available: [PDF](https://www.cse.msu.edu/~rossarun/BiometricsTextBook/Papers/Face/Ojala_LBP_PAMI02.pdf).

[7] C. Cortes and V. Vapnik, “Support-vector networks,” *Mach. Learn.*, vol. 20, no. 3, pp. 273–297, Sep. 1995, doi: 10.1007/BF00994018. [Online]. Available: [PDF](https://link.springer.com/content/pdf/10.1007/BF00994018.pdf).

[8] L. Breiman, “Random forests,” *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, Oct. 2001, doi: 10.1023/A:1010933404324. [Online]. Available: [PDF](https://www.eecis.udel.edu/~shatkay/Course/papers/BreimanRandomForests2001.pdf).

[9] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, “Gradient-based learning applied to document recognition,” *Proc. IEEE*, vol. 86, no. 11, pp. 2278–2324, Nov. 1998, doi: 10.1109/5.726791. [Online]. Available: [PDF](https://leon.bottou.org/publications/pdf/ieee-1998.pdf).

[10] C. Shorten and T. M. Khoshgoftaar, “A survey on image data augmentation for deep learning,” *J. Big Data*, vol. 6, Art. no. 60, Jul. 2019, doi: 10.1186/s40537-019-0197-0. [Online]. Available: [Trang đọc toàn văn](https://link.springer.com/article/10.1186/s40537-019-0197-0).

[11] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90. [Online]. Available: [PDF](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf).

[12] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, “MobileNetV2: Inverted residuals and linear bottlenecks,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 4510–4520, doi: 10.1109/CVPR.2018.00474. [Online]. Available: [PDF](https://openaccess.thecvf.com/content_cvpr_2018/papers/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.pdf).

[13] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 618–626, doi: 10.1109/ICCV.2017.74. [Online]. Available: [PDF](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf).

[14] asdasdasasdas, “Garbage Classification,” Kaggle dataset. Accessed: Dec. 19, 2026. [Online]. Available: [Kaggle TrashNet](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification).

[15] S. Sekar, “Waste Classification data,” ver. 1, Kaggle, 2019. Accessed: Dec. 19, 2026. [Online]. Available: [Kaggle organic/O](https://www.kaggle.com/datasets/techsash/waste-classification-data).
