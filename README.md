<div align="center">
<img alt="KBY-AI: face recognition, liveness detection, and ID verification SDKs" src="https://github-production-user-asset-6210df.s3.amazonaws.com/125717930/246971879-8ce757c3-90dc-438d-807f-3f3d29ddc064.png" width=500/>
</div>

# KBY-OCR: Document Image Denoising for OCR

KBY-OCR is a Python package that automatically denoises degraded document images to improve the results of OCR engines. It also provides thinning and binarization for image preprocessing.

<div align="left">
<img src="https://cdn.rawgit.com/sindresorhus/awesome/d7305f38d29fed78fa85652e3a63e154dd8e8829/media/badge.svg" alt="Awesome Badge"/>
<img src="https://img.shields.io/static/v1?label=%F0%9F%8C%9F&message=If%20Useful&style=style=flat&color=BC4E99" alt="Star Badge"/>
</div>

<details open>
<summary><h2>How it works</h2></summary>

https://user-images.githubusercontent.com/82228271/210924923-b115c6c2-c748-4fba-abd1-1843503a98bf.mp4

</details>
<details open>
<summary><h2>Installation</h2></summary>

```bash
pip install kbyocr
```

</details>
<details open>
<summary><h2>Documentation</h2></summary>

<h3>Denoising</h3>

```python
import cv2
from kbyocr import denoise_ocr

image = cv2.imread('test.png')
result = denoise_ocr(image)
cv2.imwrite('result.png', result)
```

<h3>Thinning</h3>

```python
import cv2
from kbyocr import thinning

image = cv2.imread('unit_test/result.png')
result = thinning(image)
cv2.imwrite('unit_test/thin.png', result)
```

<h3>Binarization</h3>

```python
import cv2
from kbyocr import binarization

image = cv2.imread('unit_test/result.png')
result = binarization(image)
cv2.imwrite('unit_test/unit_test/binary.png.png', result)
```

</details>

## Resources

- 🆔 **ID Document Liveness Detection (Linux):** [Try Here](https://web.kby-ai.com)   <span><img src="https://github.com/kby-ai/.github/assets/125717930/bcf351c5-8b7a-496e-a8f9-c236eb8ad59e" alt="badge" width="36" height="20"></span>
- 🤗 **Hugging Face:** [Visit Here](https://huggingface.co/kby-ai)  
- 📚 **Products & Resources:** [Browse Here](https://github.com/kby-ai/Product)  
- 🛟 **Help Center:** [Read Here](https://docs.kby-ai.com)  
- 💼 **KYC Verification Demo (Android):** [Check It Out](https://github.com/kby-ai/KYC-Verification-Demo-Android)  
- 🙋‍♀️ **Docker Hub:** [Explore Here](https://hub.docker.com/u/kbyai)

## 📞 Contact Us

For licensing, integration support, or custom development, contact the KBY-AI team:

🧙 **Email:** [contact@kby-ai.com](mailto:contact@kby-ai.com)</br>
🧙 **Telegram:** [@kbyaisupport](https://t.me/kbyaisupport)</br>
🧙 **WhatsApp:** [+1 (334) 840-2323](https://wa.me/+13348402323)</br>
🧙 **Discord:** [KBY-AI Community](https://discord.gg/dRQgmnEDR)</br>
