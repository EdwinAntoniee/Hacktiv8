# Library
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

# API KEY
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Styling dengan CSS
st.set_page_config(page_title="CapitalGuru", page_icon="📈", layout="centered")
st.markdown("""
    <style>
    .stApp {
        background-color: #001a4d;
        background-image: 
            repeating-linear-gradient(45deg, transparent, transparent 35px, rgba(255, 255, 255, 0.03) 35px, rgba(255, 255, 255, 0.03) 70px);
        font-family: 'Courier New', Courier, monospace;
        color: #ffffff;
    }

    [data-testid="stChatMessage"] {
        border-radius: 0px !important;
        border: 2px solid #00d4ff;
        box-shadow: 4px 4px 0px #0066cc;
        margin-bottom: 20px;
        padding: 10px;
        max-width: 70%;
    }

    [data-testid="stChatMessage"][data-testid-role="assistant"],
    .stChatMessage:has([data-testid="chatAvatarIcon-assistant"]) {
        background-color: #003366;
        border-right-width: 6px;
        color: #ffffff;
        margin-right: auto;
        margin-left: 0;
    }

    [data-testid="stChatMessage"][data-testid-role="user"],
    .stChatMessage:has([data-testid="chatAvatarIcon-user"]) {
        background-color: #004d7f;
        border-left-width: 6px;
        color: #ffffff;
        margin-left: auto;
        margin-right: 0;
    }

    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span {
        color: #ffffff !important;
    }

    .stChatInputContainer {
        border: 2px solid #00d4ff;
        box-shadow: 4px 4px 0px #0066cc;
        border-radius: 0px;
    }
    h1 {
        text-shadow: 2px 2px #0066cc;
        font-weight: 800;
        letter-spacing: -1px;
        color: #ffffff;
    }
    </style>
""", unsafe_allow_html=True)

# Database Sederhana & Inisialisasi Pesan Awal
if "memori_pengguna" not in st.session_state:
    st.session_state.memori_pengguna = {}

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant", 
            "content": "Halo! Saya **CapitalGuru**, Asisten Investasi Pintarmu. 🤖\n\nSaya bisa membantu kamu:\n* Menjelaskan berbagai instrumen investasi (dari SBN sampai Kripto).\n* Mendeteksi profil risikomu.\n* Menghitung simulasi keuntungan investasi (*compound interest*).\n\nAda yang ingin ditanyakan, atau mau kita mulai dengan mengecek profil risikomu?"        }
    ]

# Tools
def info_produk_investasi() -> str:
    """Memberikan informasi produk investasi detail kepada pengguna."""
    return """
    Kategori Produk Investasi yang tersedia:
    
    [Risiko Rendah - Cocok untuk Konservatif]
    1. SBN (Surat Berharga Negara): Dijamin 100% oleh negara, aman dari gagal bayar.
    2. Reksa Dana Pasar Uang (RDPU): Sangat likuid (mudah dicairkan), return sedikit di atas deposito.
    3. Deposito Berjangka: Simpanan bank dengan bunga tetap, risiko nyaris nol.
    
    [Risiko Menengah - Cocok untuk Moderat]
    4. Reksa Dana Obligasi (RDO): Dana ditaruh di surat utang, fluktuasi sedang.
    5. Emas Logam Mulia: Aset "safe haven", kebal inflasi, cocok untuk jangka panjang.
    
    [Risiko Tinggi - Cocok untuk Agresif]
    6. Saham (Bursa Efek): Kepemilikan perusahaan, potensi capital gain dan dividen tinggi tapi fluktuatif.
    7. Reksa Dana Saham (RDS): Dana dikelola Manajer Investasi profesional untuk dibelikan saham.
    
    [Risiko Sangat Tinggi - Cocok untuk Sangat Agresif]
    8. Cryptocurrency (Kripto): Volatilitas ekstrem, high risk high return (misal: Bitcoin).
    9. P2P Lending: Meminjamkan modal ke UMKM, return tinggi tapi ada risiko gagal bayar.
    """

def set_profil_risiko(profil: str) -> str:
    """Menyimpan profil risiko pengguna (contoh: Konservatif, Moderat, Agresif)."""
    st.session_state.memori_pengguna['risiko'] = profil
    return f"Profil risiko berhasil disimpan sebagai: {profil}."

def kalkulator_bunga(modal: int, return_persen: float, tahun: int) -> str:
    """Menghitung proyeksi hasil investasi (compound interest)."""
    hasil = modal * ((1 + (return_persen / 100)) ** tahun)
    return f"Dari modal Rp{modal:,}, dalam {tahun} tahun dengan return {return_persen}% per tahun, totalnya diproyeksikan menjadi Rp{hasil:,.2f}."

def lihat_memori_sesi() -> str:
    """Melihat data profil risiko pengguna saat ini."""
    risiko = st.session_state.memori_pengguna.get('risiko', 'Belum ditentukan')
    return f"Profil risiko pengguna saat ini: {risiko}"

investasi_tools = [info_produk_investasi, set_profil_risiko, kalkulator_bunga, lihat_memori_sesi]

# Inisialisasi Agent
if "agent" not in st.session_state:
    system_instruction = """
    Kamu adalah Asisten Investasi Pintar. Gaya bahasamu santai, formal, dan edukatif.
    Selalu perkenalkan dirimu di awal. Gunakan tools yang tersedia untuk:
    1. Menjelaskan produk (info_produk_investasi)
    2. Mencatat profil risiko (set_profil_risiko)
    3. Menghitung simulasi (kalkulator_bunga)
    """
    
    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.2,
        api_key=api_key
    )
    
    checkpointer = InMemorySaver()
    
    st.session_state.agent = create_agent(
        model=model,
        tools=investasi_tools,
        system_prompt=system_instruction,
        checkpointer=checkpointer
    )
    
    st.session_state.config = {"configurable": {"thread_id": "sesi_streamlit_01"}}

# Main Program
st.title("💸 CapitalGuru")
st.write("Konsultasikan profil risikomu dan temukan produk investasi yang pas!")
st.markdown("---")

# Render riwayat chat (Dipindah ke sini semua)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input pengguna
if prompt := st.chat_input("Tanya seputar investasi atau minta simulasi modal..."):
    # Tampilkan pesan pengguna
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Proses dari AI Agent
    with st.spinner("AI sedang memproses data..."):
        response = st.session_state.agent.invoke(
            {"messages": [{"role": "user", "content": prompt}]},
            config=st.session_state.config
        )
        raw_content = response["messages"][-1].content
        # Extract plain text from content blocks if response is a list
        if isinstance(raw_content, list):
            bot_reply = "\n".join(
                block.get("text", "") for block in raw_content 
                if isinstance(block, dict) and block.get("type") == "text"
            )
        else:
            bot_reply = str(raw_content)
    
    # Tampilkan balasan AI
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})
    with st.chat_message("assistant"):
        st.markdown(bot_reply)