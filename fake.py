import streamlit as st
import joblib

# Eğitilen model ve vektörleştiriciyi yükle
try:
    model = joblib.load("fake_news_model.pkl")
    cv = joblib.load("count_vectorizer.pkl")
except:
    st.error("Model dosyaları bulunamadı! Lütfen önce `.pkl` dosyalarını oluşturun.")
    st.stop()

st.title("📰 Sahte Haber Tespit Sistemi (Fake News Detection)")
st.write("Şüpheli bir haber başlığı girerek haberin gerçek veya sahte olma durumunu analiz edin.")

# Kullanıcı metin giriş alanı
user_headline = st.text_area(
    "Analiz edilecek İngilizce haber başlığını buraya yazın:",
    value="Cowows fly over the sky according to new government report"
)

# Tahmin Butonu
if st.button("Haberi Analiz Et"):
    if user_headline.strip() != "":
        with st.spinner("Haber yapısı analiz ediliyor..."):
            # Kullanıcı girdisini eğitilmiş vektörleştirici ile dönüştürme
            data = cv.transform([user_headline]).toarray()
            
            # Model üzerinden tahmin gerçekleştirme
            prediction = model.predict(data)[0]
            
            # Sonucu ekrana basma
            if prediction == "REAL":
                st.success("🎯 **Tahmin: GERÇEK HABER (REAL)**")
                st.write("Bu başlık güvenilir haber kaynaklarının dil yapısıyla örtüşmektedir.")
            else:
                st.error("⚠️ **Tahmin: SAHTE HABER (FAKE)**")
                st.write("Dikkat! Bu başlık yanıltıcı veya manipülatif bilgi kalıpları içermektedir.")
    else:
        st.warning("Lütfen analiz için geçerli bir başlık girin.")
