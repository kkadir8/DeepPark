# DeepPark - Akıllı Otopark Doluluk Tespiti 🅿️

**Derin öğrenme tabanlı otopark doluluk tespit sistemi.** Güvenlik kamerası görüntülerinden park alanlarının boş veya dolu olduğunu yüksek doğrulukla sınıflandırır.

> 📚 **İstanbul Topkapı Üniversitesi** — Derin Öğrenme Final Projesi  
> 👤 **Abdulkadir Gedik** — 23040301069

---

## 📌 Proje Özeti

Bu projede, otopark güvenlik kamerası görüntüleri üzerinde **ikili sınıflandırma** (Empty / Occupied) yapılmaktadır. İki farklı derin öğrenme mimarisi (**MobileNetV3** ve **ResNet18**) transfer öğrenme ile eğitilip karşılaştırılmıştır.

### Temel Özellikler
- **Transfer Learning** ile önceden eğitilmiş ImageNet ağırlıkları kullanımı
- **Data Augmentation** (yatay çevirme, döndürme, renk bozma) ile genelleme
- **Stratified Split** (%80 eğitim / %20 test) ile sınıf dengesinin korunması
- **GPU desteği** (CUDA, MPS, CPU otomatik algılama)

---

## 📊 Veri Seti

[PKLot Veri Seti](https://web.inf.ufpr.br/vri/databases/parking-lot-database/) — Otopark güvenlik kamerası görüntüleri.

| Sınıf | Görüntü Sayısı | Açıklama |
|-------|---------------:|----------|
| **Empty** | 14.032 | Boş park alanı |
| **Occupied** | 18.295 | Dolu park alanı |
| **Toplam** | **32.327** | — |

- **Görüntü Boyutu:** 224×224 px (yeniden boyutlandırılmış)
- **Bölünme:** %80 Eğitim (25.861) / %20 Test (6.466)

---

## 🏗️ Model Mimarileri

### 1. MobileNetV3-Large (Hız Odaklı)
- Hafif ve mobil cihazlara uygun mimari
- Sınıflandırıcı katmanı 2 sınıf için güncellendi
- **Learning Rate:** 0.001 | **Optimizer:** Adam | **Batch Size:** 32

### 2. ResNet18 (Endüstri Standardı)
- Deep residual learning ile güçlü özellik çıkarımı
- Son tam bağlantılı katman (fc) 2 sınıf için değiştirildi
- **Learning Rate:** 0.0001 | **Optimizer:** Adam | **Batch Size:** 32

Her iki modelde de:
- **Loss Function:** CrossEntropyLoss
- **Epoch:** 3
- **Normalizasyon:** ImageNet standart (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

---

## 🏆 Sonuçlar

| Metrik | MobileNetV3 | ResNet18 |
|--------|:-----------:|:--------:|
| **Accuracy** | %99.92 | %99.80 |
| **F1 Score** | 0.9992 | 0.9980 |
| **ROC AUC** | ~1.0000 | ~1.0000 |
| **Eğitim Süresi** | ~Daha hızlı | ~Daha yavaş |
| **Model Boyutu** | 16 MB | 43 MB |

### Confusion Matrix Sonuçları

**MobileNetV3** (6.466 test görüntüsü üzerinde yalnızca 5 hata):

|  | Tahmin: Empty | Tahmin: Occupied |
|--|:---:|:---:|
| **Gerçek: Empty** | 2.803 | 3 |
| **Gerçek: Occupied** | 2 | 3.658 |

**ResNet18** (6.466 test görüntüsü üzerinde 13 hata):

|  | Tahmin: Empty | Tahmin: Occupied |
|--|:---:|:---:|
| **Gerçek: Empty** | 2.800 | 6 |
| **Gerçek: Occupied** | 7 | 3.653 |

---

## 📁 Proje Yapısı

```
DeepPark/
├── README.md
├── ABDULKADİR_GEDİK_..._FinalProjectReport.pdf  # Final raporu
├── ABDULKADİR_GEDİK_..._ProjeSunum.pdf           # Proje sunumu
├── 2012-09-12/                  # Veri seti (PKLot) — aşağıdan indirilebilir
│   ├── Empty/                   # 14.032 boş park yeri görüntüsü
│   └── Occupied/                # 18.295 dolu park yeri görüntüsü
├── MobileNet/
│   ├── ABDULKADİR_GEDİK_..._MobileNet.ipynb   # Eğitim notebook'u
│   └── Abdulkadir_Gedik_MobileNet.pth          # Eğitilmiş model ağırlıkları (16 MB)
└── ResNet18/
    ├── ABDULKADİR_GEDİK_..._ResNet18.ipynb     # Eğitim notebook'u
    └── Abdulkadir_Gedik_ResNet18.pth            # Eğitilmiş model ağırlıkları (43 MB)
```

> ⚠️ **Not:** Veri seti (~132 MB, 32.327 görüntü) boyutu nedeniyle repoya dahil edilmemiştir. [PKLot Veri Seti](https://web.inf.ufpr.br/vri/databases/parking-lot-database/) sayfasından indirip `2012-09-12/` klasörüne yerleştirebilirsiniz.

---

## ⚙️ Kurulum ve Çalıştırma

### Gereksinimler

```bash
pip install torch torchvision scikit-learn matplotlib seaborn numpy
```

### Eğitimi Tekrar Çalıştırma

1. İlgili notebook dosyasını açın (MobileNet veya ResNet18 klasörü)
2. `VERI_YOLU` değişkenini veri setinizin yoluna güncelleyin
3. Tüm hücreleri sırayla çalıştırın

### Eğitilmiş Modeli Yükleme (Inference)

```python
import torch
from torchvision import models
import torch.nn as nn

# MobileNetV3
model = models.mobilenet_v3_large()
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
model.load_state_dict(torch.load("MobileNet/Abdulkadir_Gedik_MobileNet.pth", map_location="cpu"))
model.eval()

# veya ResNet18
model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("ResNet18/Abdulkadir_Gedik_ResNet18.pth", map_location="cpu"))
model.eval()
```

---

## 🛠️ Kullanılan Teknolojiler

| Teknoloji | Versiyon / Açıklama |
|-----------|-------------------|
| Python | 3.x |
| PyTorch | Derin öğrenme framework'ü |
| torchvision | Önceden eğitilmiş modeller ve veri dönüşümleri |
| scikit-learn | Metrik hesaplama ve veri bölme |
| matplotlib | Grafik ve görselleştirme |
| seaborn | Confusion matrix ısı haritası |
| NumPy | Sayısal işlemler |

---

## 📜 Lisans

Bu proje akademik amaçlı geliştirilmiştir.

---

<p align="center">
  <b>İstanbul Topkapı Üniversitesi — 2025</b>
</p>
