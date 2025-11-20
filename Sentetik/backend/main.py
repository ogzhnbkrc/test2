# main.py
import streamlit as st
import os
import re
from dotenv import load_dotenv
from data_generator import SyntheticDataGenerator

# .env dosyasını yükle
load_dotenv()

# Güvenli dosya adı kontrolü
def is_safe_filename(filename: str) -> bool:
    if not filename.strip():
        return False
    # Sadece harf, rakam, altçizgi, tire ve .csv izin ver
    return bool(re.match(r'^[a-zA-Z0-9_-]+\.csv$', filename))

st.set_page_config(page_title="Sentetik Veri Üretici", layout="centered")
st.title("🧠 Güvenli Sentetik Veri Üretici")
st.markdown("---")

# API key kontrolü
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("⚠️ OPENAI_API_KEY .env dosyasında bulunamadı! Lütfen .env dosyası oluşturun.")
    st.stop()

# Sidebar ayarlar
with st.sidebar:
    st.header("Ayarlar")
    model = st.selectbox("Model Seçin", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"])
    num_samples = st.slider("Üretilecek Veri Sayısı", 1, 1000, 100)
    temperature = st.slider("Temperature", 0.0, 2.0, 0.7)

st.info("Türkçe tablo şeması tanımlayın. Her satır bir alan olsun: `alan_adi: tip - açıklama`")

schema_text = st.text_area(
    "Tablo Şeması",
    value="""isim: string - Türk isim soyisim
yas: integer - 18-80 arası
meslek: string - BT, sağlık, eğitim, finans vb.
maas: integer - Aylık TL cinsinden
sehir: string - Türkiye şehirleri
evli: boolean - Evli mi?
cinsiyet: string - Erkek/Kadın""",
    height=300
)

output_filename = st.text_input("Çıktı Dosya Adı", value="sentetik_veri.csv")

if st.button("🚀 Sentetik Veri Üret", type="primary"):
    if not is_safe_filename(output_filename):
        st.error("Geçersiz dosya adı! Sadece harf, rakam, _ - kullanın ve .csv ile bitsin.")
        st.stop()

    with st.spinner("Veriler üretiliyor, lütfen bekleyin..."):
        try:
            generator = SyntheticDataGenerator(api_key=api_key)
            df = generator.generate(
                schema=schema_text,
                num_samples=num_samples,
                model=model,
                temperature=temperature
            )

            os.makedirs("outputs", exist_ok=True)
            output_path = f"outputs/{output_filename}"
            df.to_csv(output_path, index=False, encoding="utf-8-sig")  # Excel'de Türkçe karakter için

            st.success(f"✅ {num_samples} adet sentetik veri üretildi!")
            st.dataframe(df, use_container_width=True)

            with open(output_path, "rb") as f:
                st.download_button(
                    label="📥 CSV İndir",
                    data=f,
                    file_name=output_filename,
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Hata: {str(e)}")
            st.write("Detay:", e)