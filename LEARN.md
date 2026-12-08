# LEARN.md — Projeyi baştan sona anlıyorum

## 1. Churn nedir?
Churn (müşteri kaybı), müşterinin aboneliği bırakıp gitmesidir. Telekomda yeni müşteri bulmak, mevcut müşteriyi elde tutmaktan çok daha pahalıdır.
Amacımız: **kim gidecek?** (tahmin), **neden?** (açıklama), **ne yapmalı?** (öneri).

## 2. Veriyi nasıl temizledik?
IBM Telco veri seti: 7.043 müşteri, 20 özellik. Tek sorun: `TotalCharges` sütunu metin olarak geldi ve 11 satırı boştu.
Bu müşterilerin hepsi `tenure = 0` (yeni katılmış, henüz fatura kesilmemiş). Sayıya çevirdik, boşlukları 0 yaptık. `customerID` bilgi taşımadığı için attık,
`Churn` Yes/No → 1/0 yaptık. Bu işlem `src/data.py` içinde.

## 3. Train/test neden ayrılır?
Sınava girmeden önce soruları ezberleyen öğrenci gibi: model eğitim verisini ezberlerse ona iyi puan verir ama yeni müşteride başarısız olur.
Verinin %20'sini **hiç görmeden** kenara koyarız; model sadece son sınavda bu veriyle ölçülür. `stratify` ile iki parçada da churn oranı aynı kalır,
`random_state=42` ile her çalıştırmada aynı bölünme gelir.

## 4. Pipeline neden önemli?
Ölçekleme ve one-hot kodlama gibi hazırlıkları modelle tek pakete (Pipeline) koyarız. Böylece:
- Hazırlık **sadece eğitim verisinden** öğrenilir → **veri sızıntısı** (test verisinin bilgisinin eğitime karışması) olmaz.
- Uygulamada yeni müşteri geldiğinde aynı adımlar otomatik uygulanır.
`ColumnTransformer` sayısal sütunlara ölçekleme, kategorik sütunlara one-hot (her seçenek için 0/1 sütunu) uygular.

## 5. Neden 3 model denedik?
- **Logistic Regression:** basit, hızlı, yorumlanabilir; "temel model" (baseline). Karmaşık model bunu geçemiyorsa karmaşıklığa gerek yoktur.
- **Random Forest:** çok sayıda karar ağacının ortalaması.
- **Gradient Boosting:** ağaçları sırayla kurar, her yeni ağaç öncekinin hatasını düzeltir.
Hangisinin iyi olduğunu önceden bilemeyiz; **5 katlı cross-validation** ile eğitim verisini 5 parçaya bölüp her parçayı sırayla sınav yaparak adil karşılaştırdık.
Sonuç: üçü birbirine çok yakın; Gradient Boosting PR-AUC'de az farkla kazandı.

## 6. Metrikler (günlük hayat örneği)
Diyelim 100 müşteriden 27'si gidecek.
- **Accuracy (doğruluk):** "Kimse gitmez" desek %73 doğru oluruz ama hiçbir işe yaramaz. Dengesiz veride yanıltıcıdır, tek başına kullanmadık.
- **Precision (kesinlik):** "Gidecek" dediğimiz 10 kişinin kaçı gerçekten gidiyor? 5 ise precision 0,5. Yanlış alarm = boşa harcanan kampanya parası.
- **Recall (yakalama):** Gerçekten gidecek 27 kişinin kaçını yakaladık? 22 ise recall ≈ 0,81. Kaçırılan müşteri = kaybedilen gelir.
- **F1:** precision ve recall'un dengeli ortalaması.
- **ROC-AUC:** Rastgele bir giden ve rastgele bir kalan müşteri seçersek, modelin gideni daha riskli bulma olasılığı. 0,5 = yazı-tura, 1 = mükemmel. Bizde ~0,84.
- **PR-AUC:** Precision-recall eğrisinin altındaki alan; az görülen sınıf (churn) için daha duyarlıdır.
- **Confusion matrix:** 4 kutu: doğru/yanlış alarm ve kaçırılan/doğru bilinen.

## 7. Eşiği neden maliyete göre seçtik?
Model olasılık verir (örn. %48). "Hangi olasılıktan sonra kampanya yapalım?" sorusunun cevabı istatistik değil **para**dır.
Varsayımlar: müşteriyi kaybetmek 3.000 TL, kampanya 300 TL, kampanya giden müşterilerin %40'ını kurtarır.
Eşiği düşürürsek çok kişiye kampanya yaparız (pahalı ama az kaçırırız), yükseltirsek az kampanya ama çok kayıp. Toplam maliyeti en küçük yapan eşik %48 çıktı.
Eşik, eğitim verisinin "out-of-fold" tahminlerinden seçildi; test verisine bakılmadı. Uygulamada kaydırıcılarla değiştirebilirsin.

## 8. Feature importance nasıl okunur?
**Permutation importance:** Bir sütunun değerlerini karıştırırız; model skoru ne kadar düşerse o sütun o kadar önemlidir.
Bizde en önemliler `Contract` (sözleşme tipi) ve `tenure` (müşteri süresi). Dikkat: bu **neden-sonuç değil, ilişki** gösterir —
sözleşmeyi uzatmak tek başına kaybı azaltır diye garanti yoktur.
Tekil müşteri için: her özelliği "tipik müşteri" değeriyle değiştirip riskin ne kadar düştüğüne bakarız; en çok düşüren 3 özellik "ilk 3 neden"dir.
Öneriler (`src/explain.py` → `recommend`) basit if-else kurallarıdır.

## Mülakatta sorulabilecek 10 soru
1. **Churn nedir, neden önemli?** Müşterinin ayrılması; yeni müşteri kazanmak elde tutmaktan pahalı olduğu için tahmini değerlidir.
2. **Veri sızıntısı nedir, nasıl önledin?** Test bilgisinin eğitime karışması; ölçekleme/kodlamayı Pipeline içinde, yalnızca eğitim verisinde öğrenerek.
3. **Neden accuracy kullanmadın?** %73,5 müşteri kalıyor; "kimse gitmez" modeli de %73,5 doğru ama hiç churner yakalamaz. Precision/recall/PR-AUC kullandım.
4. **Precision ve recall farkı?** Precision: uyardıklarımızın ne kadarı doğru. Recall: gerçek churn'lerin ne kadarını yakaladık.
5. **Neden Logistic Regression ile başladın?** Basit ve yorumlanabilir temel model; karmaşık modeller buna göre değerlendirilir.
6. **Cross-validation ne işe yarar?** Tek bir bölünmeye bağlı şansı azaltır; modeli 5 farklı parçada test edip ortalama alır.
7. **Sınıf dengesizliğiyle nasıl başa çıktın?** `class_weight="balanced"` ve maliyete dayalı eşik seçimi.
8. **Eşiği nasıl seçtin?** Kayıp/kampanya maliyeti varsayımlarıyla toplam maliyeti en aza indiren olasılık eşiği; eğitim verisinde out-of-fold tahminlerle.
9. **Modeli nasıl açıkladın?** Global: permutation importance; tekil: özelliği tipik değerle değiştirip riskteki düşüşe bakma; öneriler kural tabanlı.
10. **Sınırlamalar neler?** Tek statik veri seti, varsayımsal maliyetler, nedensellik değil korelasyon, kampanyaların gerçek etkisi test edilmedi, veri kayması izlenmiyor.
