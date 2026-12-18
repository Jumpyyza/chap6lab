# Chapter 6 Homework: การพัฒนาโปรแกรมฝั่งลูกข่ายร่วมกับ AI Model

## 👤 ผู้จัดทำ

| | |
|---|---|
| **ชื่อ-นามสกุล** | ธนดล จิตหาญ |
| **รหัสนักศึกษา** | 6814951009 |
| **อีเมล** | 6814951009@rbru.ac.th |

---

## 🤖 โมเดล AI ที่ใช้

**Depth Anything V2 (Small)** — โมเดลประมาณค่าความลึกจากภาพเดียว (Monocular Depth Estimation)

- โมเดล (เวอร์ชัน ONNX สำหรับเบราว์เซอร์): https://huggingface.co/onnx-community/depth-anything-v2-small
- โมเดลต้นฉบับ: https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf
- เปเปอร์: *Depth Anything V2* (Yang et al., 2024) — https://arxiv.org/abs/2406.09414
- ไลบรารีที่ใช้รันโมเดล: [Transformers.js](https://huggingface.co/docs/transformers.js) (ONNX Runtime Web)

> ต่อยอดจาก **แบบฝึกหัดที่ 2 (TensorFlow.js / MobileNet)** ซึ่งรันโมเดลบนเบราว์เซอร์โดยไม่ต้องใช้ API
> แต่เปลี่ยนจากงาน *จำแนกประเภทภาพ (Image Classification)* มาเป็นงาน *ประมาณค่าความลึก (Depth Estimation)*
> ที่ให้ผลลัพธ์เป็นภาพ (ค่าความลึกทุกพิกเซล) แทนที่จะเป็นชื่อคลาสเพียงชื่อเดียว

---

## 📋 รายละเอียดการทำงานของแอปพลิเคชัน

แอปนี้เป็น **เว็บแอปฝั่งลูกข่าย (Client-Side Web App)** ที่รับภาพ 2 มิติธรรมดา แล้วให้ AI คาดการณ์ว่า
**แต่ละพิกเซลในภาพอยู่ใกล้หรือไกลจากกล้องแค่ไหน** จากนั้นแสดงผลเป็น "แผนที่ความลึก (Depth Map)" แบบสี
โดยประมวลผลทั้งหมดบนเครื่องของผู้ใช้ — **ไม่มีการส่งภาพไปยังเซิร์ฟเวอร์** และไม่ต้องใช้ API Key

### ความสามารถ
- 📁 **อัปโหลดภาพ** จากเครื่องเพื่อประมาณค่าความลึก
- 🖼️ **ภาพตัวอย่าง** กดปุ่มเดียวเพื่อทดสอบได้ทันที
- 📷 **กล้องเว็บแคมแบบ Real-time** ประมวลผลภาพจากกล้องต่อเนื่อง พร้อมแสดง FPS
- 🎨 **เปลี่ยน Colormap** ได้ 3 แบบ (Inferno / Turbo / Grayscale) โดยไม่ต้องรันโมเดลใหม่
- 💾 **ดาวน์โหลดผลลัพธ์** เป็นไฟล์ `depth_map.png`
- ⚡ ใช้ **WebGPU** อัตโนมัติถ้าเบราว์เซอร์รองรับ (เร็วกว่า) ถ้าไม่รองรับจะใช้ **WASM (CPU)** แทน
- แสดงสถิติ: ขนาดภาพ, ขนาด output ของโมเดล, เวลา inference และอุปกรณ์ที่ใช้

### ขั้นตอนการทำงาน
1. **โหลดโมเดล** — เมื่อเปิดหน้าเว็บ Transformers.js จะดาวน์โหลดโมเดล `depth-anything-v2-small` (ไฟล์ ONNX)
   จาก Hugging Face Hub แล้วเก็บไว้ใน cache ของเบราว์เซอร์ (ครั้งต่อไปโหลดเร็วขึ้น) พร้อมแสดง % ความคืบหน้า
2. **รับภาพ** — จากการอัปโหลด, ภาพตัวอย่าง หรือเฟรมจากกล้อง แล้วย่อด้านยาวให้ไม่เกิน 640px เพื่อความเร็ว
3. **เตรียมข้อมูล (Preprocessing)** — `pipeline('depth-estimation')` ปรับขนาดภาพ/normalize ตามที่โมเดลต้องการให้อัตโนมัติ
4. **Inference** — โมเดล (Vision Transformer, ViT-S encoder + DPT decoder) ทำนายค่า *relative depth* ของทุกพิกเซล
5. **Postprocessing** — ปรับค่าความลึกกลับเป็นขนาดภาพเดิมและ normalize เป็น 0–255
6. **แสดงผล** — แปลงค่าความลึกเป็นสีด้วยตาราง Colormap (LUT 256 ค่า) วาดลง `<canvas>` คู่กับภาพต้นฉบับ
   (สีสว่าง = ใกล้กล้อง, สีมืด = ไกลจากกล้อง)

---

## ⚙️ วิธีติดตั้งและการรันโปรแกรม (Setup Instructions)

ต้องใช้: เบราว์เซอร์รุ่นใหม่ (Chrome / Edge แนะนำ) + Python 3 (สำหรับเปิด Local Server) + อินเทอร์เน็ต (ครั้งแรก ใช้โหลดโมเดล ~25 MB)

```bash
# 1. Clone โปรเจกต์
git clone https://github.com/Jumpyyza/chap6lab.git
cd chap6lab/Chapter6

# 2. (ไม่บังคับ) สร้างและเปิด venv — แอปนี้ไม่ต้องติดตั้งแพ็กเกจ Python เพิ่ม (ดู requirements.txt)
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt   # ไม่มีแพ็กเกจให้ติดตั้ง (มีแต่คอมเมนต์อธิบาย)

# 3. เปิด Local Server (ต้องเปิดผ่าน server เพื่อเลี่ยงปัญหา CORS ของ ES Module / การใช้กล้อง)
python -m http.server 8000
# หรือใช้ Node.js:  npx http-server -p 8000
```

4. เปิดเบราว์เซอร์ไปที่ **http://localhost:8000/index.html**
5. รอจนสถานะขึ้น "✅ โหลดโมเดลเรียบร้อย" แล้วกด **ใช้ภาพตัวอย่าง**, **อัปโหลดภาพ** หรือ **เปิดกล้อง**

> หมายเหตุ: การใช้กล้องต้องเปิดผ่าน `http://localhost` หรือ `https://` เท่านั้น (ข้อกำหนดความปลอดภัยของเบราว์เซอร์)

---

## 🖼️ รูปภาพผลการทำงาน (Screenshots / Demo)

### 1. หน้าแรกหลังโหลดโมเดลสำเร็จ
![โหลดโมเดลสำเร็จ](screenshots/01_model_loaded.png)

### 2. ผลการประมาณค่าความลึกจากภาพตัวอย่าง (Colormap: Inferno)
![Depth Map Inferno](screenshots/02_depth_inferno.png)

### 3. เปลี่ยน Colormap เป็น Turbo
![Depth Map Turbo](screenshots/03_depth_turbo.png)

---

## 📂 โครงสร้างไฟล์

```text
Chapter6/
├── index.html         โค้ดหลักของแอป (HTML + CSS + JavaScript)
├── requirements.txt   รายการ dependencies (ไม่มีแพ็กเกจ Python ที่ต้องติดตั้ง)
├── README.md          ไฟล์นี้
└── screenshots/       ภาพผลการทำงาน
```
