"""
app.py — LSB Image Steganography & Basic Steganalysis
======================================================
Full-stack Streamlit web application demonstrating:
  • LSB embedding / extraction
  • MSE & PSNR distortion metrics
  • Histogram analysis + chi-square LSB steganalysis
  • Educational theory section

Run with:  streamlit run app.py
"""

import io
import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image
from scipy.stats import chi2 as chi2_dist

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Page configuration okk
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LSB Steganography & Steganalysis",
    layout="wide",
)
st.set_option("client.toolbarMode", "viewer")
# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# Sentinel appended to every embedded message so extraction knows where to stop.
# Chosen to be unlikely in normal text; can be made binary-safe if needed.
DELIMITER = "\x00\x01\x00\x01\x00\x01\x00\x01"   # 8 non-printable bytes


# ─────────────────────────────────────────────────────────────────────────────
# Bit-conversion helpers
# ─────────────────────────────────────────────────────────────────────────────

def text_to_bits(text: str) -> str:
    """
    Encode a UTF-8 string to a flat binary string ('0'/'1' characters).
    Each character becomes one or more bytes; each byte becomes 8 bits,
    MSB first.
    """
    return "".join(format(byte, "08b") for byte in text.encode("utf-8"))


def bits_to_text(bits: str) -> str:
    """
    Decode a flat binary string back to a UTF-8 string.
    Incomplete trailing bytes are silently dropped.
    """
    chars = []
    for i in range(0, len(bits) - 7, 8):
        chars.append(chr(int(bits[i : i + 8], 2)))
    return "".join(chars)


# ─────────────────────────────────────────────────────────────────────────────
# LSB Embedding
# ─────────────────────────────────────────────────────────────────────────────

def embed_lsb(cover_img: Image.Image, message: str) -> Image.Image:
    """
    Embed *message* into *cover_img* using sequential 1-bit LSB substitution.

    Algorithm
    ---------
    1. Convert the message (plus a DELIMITER sentinel) to a binary string.
    2. Flatten the image's RGB pixel array into a 1-D byte array.
    3. For each message bit at position i:
           pixel_byte[i] = (pixel_byte[i] & 0xFE) | int(bit)
       This clears the LSB and sets it to the desired bit value.
       Changing the LSB shifts a colour channel value by at most ±1 (out of 255),
       which is imperceptible.
    4. Reshape the byte array back and return a new PIL image.

    Parameters
    ----------
    cover_img : PIL.Image  — the carrier image (any size, converted to RGB).
    message   : str        — plaintext secret (UTF-8).

    Returns
    -------
    PIL.Image  — the stego image (RGB, lossless).

    Raises
    ------
    ValueError if the message (+ delimiter) exceeds the image's bit capacity.
    """
    img = cover_img.convert("RGB")
    pixels = np.array(img, dtype=np.uint8)
    flat = pixels.flatten()                      # shape: H * W * 3 (one byte per channel)

    payload_bits = text_to_bits(message + DELIMITER)
    capacity_bits = len(flat)                    # 1 bit storable per channel byte

    if len(payload_bits) > capacity_bits:
        max_chars = (capacity_bits // 8) - len(DELIMITER)
        raise ValueError(
            f"Message too long: needs {len(payload_bits)} bits but image "
            f"holds only {capacity_bits} bits (~{max_chars} UTF-8 characters)."
        )

    # Overwrite LSBs with message bits
    for i, bit in enumerate(payload_bits):
        flat[i] = (flat[i] & 0xFE) | int(bit)   # mask out LSB, insert bit

    stego_pixels = flat.reshape(pixels.shape)
    return Image.fromarray(stego_pixels, "RGB")


# ─────────────────────────────────────────────────────────────────────────────
# LSB Extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_lsb(stego_img: Image.Image) -> str:
    """
    Extract a message previously embedded with embed_lsb().

    Algorithm
    ---------
    1. Flatten the stego image's RGB bytes into a 1-D array.
    2. Read the LSB (bit 0) of every byte in order, building a bit string.
    3. Decode bytes one at a time (8 bits each) into UTF-8 characters.
    4. After each character, check whether the accumulated text ends with
       DELIMITER.  If so, strip the delimiter and return the message.

    Parameters
    ----------
    stego_img : PIL.Image — the stego image (must be lossless; JPEG will fail).

    Returns
    -------
    str — the recovered plaintext.

    Raises
    ------
    ValueError if the DELIMITER is never found (image not a valid stego image).
    """
    img = stego_img.convert("RGB")
    flat = np.array(img, dtype=np.uint8).flatten()

    # Extract all LSBs at once (vectorised)
    lsb_array = (flat & 1).astype(np.uint8)
    # Group into bytes and decode
    chars = []
    n_bytes = len(lsb_array) // 8
    for i in range(n_bytes):
        byte_bits = lsb_array[i * 8 : i * 8 + 8]
        char_code = int("".join(byte_bits.astype(str)), 2)
        try:
            chars.append(chr(char_code))
        except (ValueError, OverflowError):
            chars.append("\x00")

        # Check for delimiter every time we've accumulated at least its length
        if len(chars) >= len(DELIMITER):
            current = "".join(chars)
            if current.endswith(DELIMITER):
                return current[: -len(DELIMITER)]

    raise ValueError(
        "No hidden message found: DELIMITER not detected. "
        "Ensure the image is a valid stego image saved losslessly (PNG/BMP/TIFF)."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Distortion Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_mse(orig: np.ndarray, stego: np.ndarray) -> float:
    """
    Mean Squared Error between two images.

    MSE = (1 / N) * Σ (original_i − stego_i)²

    where N is the total number of pixel channel values.
    A lower MSE means less distortion.  MSE = 0 means the images are identical.
    """
    return float(
        np.mean((orig.astype(np.float64) - stego.astype(np.float64)) ** 2)
    )


def compute_psnr(mse: float, max_val: float = 255.0) -> float:
    """
    Peak Signal-to-Noise Ratio.

    PSNR = 10 · log₁₀(MAX² / MSE)

    For 8-bit images MAX = 255.  A higher PSNR means better quality.
    Returns float('inf') when MSE == 0 (images are identical).
    Typical LSB steganography achieves PSNR > 50 dB, well above human
    perceptual thresholds (~30 dB).
    """
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((max_val ** 2) / mse)


# ─────────────────────────────────────────────────────────────────────────────
# Steganalysis — Chi-Square Pairs-of-Values test
# ─────────────────────────────────────────────────────────────────────────────

def chi_square_lsb(img: Image.Image):
    """
    Chi-Square Pairs-of-Values (PoV) LSB steganalysis.

    Background
    ----------
    In a natural (clean) image the histogram of pixel values is shaped by
    scene statistics; adjacent values 2k and 2k+1 generally occur at
    *different* frequencies.

    When LSB steganography embeds a pseudo-random (or long) message, every
    even value 2k may become 2k+1 (if the message bit is 1) and every odd
    2k+1 may become 2k (if the message bit is 0).  Over many pixels this
    **equalises** the frequency of each pair {2k, 2k+1}.

    The test
    --------
    For each of the 128 value pairs k = 0 … 127:
        n₁ = freq(2k),   n₂ = freq(2k+1),   n̄ = (n₁+n₂)/2
        χ²_k = [(n₁ − n̄)² + (n₂ − n̄)²] / n̄

    Σ χ²_k ~ χ²(df=128) under the null hypothesis that each pair has
    equal frequency (i.e. the image has been modified by LSB embedding).
    A small p-value (< 0.05) rejects that hypothesis → likely clean.
    A large p-value means we cannot reject equal-pair frequencies → likely stego.

    Parameters
    ----------
    img : PIL.Image — image to test (converted to RGB, all channels merged).

    Returns
    -------
    (chi2_stat, p_value, per_pair_chi2_array)
    """
    arr = np.array(img.convert("RGB"), dtype=np.uint8).flatten()
    counts = np.bincount(arr, minlength=256).astype(np.float64)   # 256 bins

    chi2_total = 0.0
    per_pair = np.zeros(128)

    for k in range(128):
        n1 = counts[2 * k]
        n2 = counts[2 * k + 1]
        total = n1 + n2
        if total == 0:
            continue
        expected = total / 2.0
        contribution = ((n1 - expected) ** 2 + (n2 - expected) ** 2) / expected
        chi2_total += contribution
        per_pair[k] = contribution

    # p-value from chi-square distribution with 128 degrees of freedom
    p_value = 1.0 - chi2_dist.cdf(chi2_total, df=128)
    return chi2_total, p_value, per_pair


# ─────────────────────────────────────────────────────────────────────────────
# Utility — image to bytes for download
# ─────────────────────────────────────────────────────────────────────────────

def image_to_bytes(img: Image.Image) -> bytes:
    """Save a PIL image to a PNG byte buffer and return the bytes."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

st.title("🔐 LSB Image Steganography & Steganalysis")
st.caption(
    "Embed hidden messages into images · Measure perceptual distortion · "
    "Detect hidden data with statistical analysis"
)

tab_embed, tab_dist, tab_stega, tab_theory = st.tabs(
    [
        "📥  Embed & Extract",
        "📊  Distortion Metrics",
        "🔍  Steganalysis",
        "📚  Theory & Limitations",
    ]
)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — Embed & Extract
# ═════════════════════════════════════════════════════════════════════════════
with tab_embed:
    col_left, col_right = st.columns(2, gap="large")

    # ── Embed panel ──────────────────────────────────────────────────────────
    with col_left:
        st.subheader("Embed a Secret Message")
        st.markdown(
            "Upload a **lossless** cover image (PNG, BMP, or TIFF). "
            "JPEG is not supported — lossy compression destroys LSBs."
        )

        cover_upload = st.file_uploader(
            "Cover image",
            type=["png", "bmp", "tiff", "tif"],
            key="cover_upload",
        )
        secret_text = st.text_area(
            "Secret message (UTF-8)",
            height=140,
            placeholder="Type your secret message here…",
        )

        if cover_upload:
            cover_pil = Image.open(cover_upload).convert("RGB")
            w, h = cover_pil.size
            capacity_chars = (w * h * 3) // 8 - len(DELIMITER)
            st.caption(
                f"Image: {w}×{h} px · "
                f"Max capacity ≈ {capacity_chars:,} UTF-8 characters"
            )
            st.image(cover_pil, caption="Cover image preview", use_container_width=True)

        if st.button("Embed Message", type="primary", key="btn_embed"):
            if cover_upload is None:
                st.error("Please upload a cover image.")
            elif not secret_text.strip():
                st.error("Please enter a message to embed.")
            else:
                cover_pil = Image.open(cover_upload).convert("RGB")
                try:
                    with st.spinner("Embedding…"):
                        stego_pil = embed_lsb(cover_pil, secret_text)
                    # Persist in session state so Distortion tab can use them
                    st.session_state["cover_pil"] = cover_pil
                    st.session_state["stego_pil"] = stego_pil

                    st.success(
                        f"Message embedded successfully! "
                        f"({len(secret_text)} characters → "
                        f"{len(text_to_bits(secret_text + DELIMITER))} bits)"
                    )
                    st.image(
                        stego_pil,
                        caption="Stego image (visually identical to cover)",
                        use_container_width=True,
                    )
                    st.download_button(
                        "⬇  Download Stego Image (PNG)",
                        data=image_to_bytes(stego_pil),
                        file_name="stego_image.png",
                        mime="image/png",
                    )
                except ValueError as exc:
                    st.error(str(exc))

    # ── Extract panel ────────────────────────────────────────────────────────
    with col_right:
        st.subheader("Extract Hidden Message")
        st.markdown(
            "Upload the **stego image** that was saved from the Embed panel. "
            "It must not have been re-compressed (JPEG will fail)."
        )

        stego_upload = st.file_uploader(
            "Stego image",
            type=["png", "bmp", "tiff", "tif"],
            key="stego_upload",
        )

        if stego_upload:
            st.image(
                Image.open(stego_upload),
                caption="Stego image preview",
                use_container_width=True,
            )

        if st.button("Extract Message", type="primary", key="btn_extract"):
            if stego_upload is None:
                st.error("Please upload a stego image.")
            else:
                stego_pil_ext = Image.open(stego_upload)
                try:
                    with st.spinner("Extracting…"):
                        recovered = extract_lsb(stego_pil_ext)
                    st.success("Hidden message recovered!")
                    st.text_area(
                        "Recovered message",
                        value=recovered,
                        height=200,
                        key="recovered_msg",
                    )
                except ValueError as exc:
                    st.error(str(exc))


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — Distortion Metrics
# ═════════════════════════════════════════════════════════════════════════════
with tab_dist:
    st.subheader("Cover vs. Stego — Distortion Metrics")
    st.markdown(
        "Upload both images manually **or** use the pair generated in the "
        "Embed tab (they are remembered in the session)."
    )

    use_session = (
        "cover_pil" in st.session_state and "stego_pil" in st.session_state
    )
    if use_session:
        st.info(
            "Session images detected from the Embed tab. "
            "You can also upload different images below."
        )

    d_col1, d_col2 = st.columns(2)
    with d_col1:
        dist_cover_up = st.file_uploader(
            "Original cover image",
            type=["png", "bmp", "tiff", "tif"],
            key="dist_cover",
        )
    with d_col2:
        dist_stego_up = st.file_uploader(
            "Stego image",
            type=["png", "bmp", "tiff", "tif"],
            key="dist_stego",
        )

    if st.button("Calculate Metrics", type="primary", key="btn_metrics"):
        # Prefer freshly uploaded images; fall back to session state
        if dist_cover_up and dist_stego_up:
            c_pil = Image.open(dist_cover_up).convert("RGB")
            s_pil = Image.open(dist_stego_up).convert("RGB")
        elif use_session and not dist_cover_up and not dist_stego_up:
            c_pil = st.session_state["cover_pil"]
            s_pil = st.session_state["stego_pil"]
        else:
            st.error(
                "Please upload both images, or first embed a message in the "
                "Embed tab to populate the session."
            )
            st.stop()

        c_arr = np.array(c_pil, dtype=np.uint8)
        s_arr = np.array(s_pil, dtype=np.uint8)

        if c_arr.shape != s_arr.shape:
            st.error(
                f"Image dimensions differ: cover={c_arr.shape} stego={s_arr.shape}. "
                "Both images must have the same size and colour depth."
            )
            st.stop()

        mse = compute_mse(c_arr, s_arr)
        psnr = compute_psnr(mse)

        # ── Side-by-side preview ─────────────────────────────────────────
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(c_pil, caption="Original cover image", use_container_width=True)
        with img_col2:
            st.image(s_pil, caption="Stego image", use_container_width=True)

        # ── Metric cards ─────────────────────────────────────────────────
        m1, m2 = st.columns(2)
        m1.metric(
            "MSE (Mean Squared Error)",
            f"{mse:.6f}",
            help="Average squared difference per pixel channel. Lower = less distortion.",
        )
        psnr_label = f"{psnr:.2f} dB" if not math.isinf(psnr) else "∞ dB (images identical)"
        m2.metric(
            "PSNR (Peak Signal-to-Noise Ratio)",
            psnr_label,
            help="Higher = better quality. > 40 dB is visually lossless.",
        )

        # ── Quality interpretation table ─────────────────────────────────
        st.markdown("""
#### Interpreting PSNR

| PSNR range | Perceptual quality |
|---|---|
| **> 40 dB** | Visually lossless — difference imperceptible |
| 30 – 40 dB | Good — minor noise, usually acceptable |
| 20 – 30 dB | Fair — visible but tolerable degradation |
| **< 20 dB** | Poor — obvious artefacts |

1-bit LSB embedding on a typical image yields PSNR ≈ **51 dB**, far above
the perceptual threshold, which is why LSB steganography is so effective.
""")

        # ── Difference image (amplified for visibility) ───────────────────
        diff = np.abs(c_arr.astype(np.int32) - s_arr.astype(np.int32)).astype(np.uint8)
        amplified = np.clip(diff.astype(np.int32) * 64, 0, 255).astype(np.uint8)
        st.image(
            amplified,
            caption=(
                "Difference image amplified ×64 — "
                "bright pixels show where the images differ. "
                "Without amplification this would be pure black."
            ),
            use_container_width=True,
        )

        # ── Per-channel MSE bar chart ─────────────────────────────────────
        channel_names = ["Red", "Green", "Blue"]
        channel_mse = [
            float(np.mean((c_arr[:, :, i].astype(np.float64) - s_arr[:, :, i].astype(np.float64)) ** 2))
            for i in range(3)
        ]
        fig_mse, ax_mse = plt.subplots(figsize=(5, 3))
        bars = ax_mse.bar(channel_names, channel_mse, color=["#e74c3c", "#2ecc71", "#3498db"])
        ax_mse.set_ylabel("MSE")
        ax_mse.set_title("Per-channel MSE")
        for bar, val in zip(bars, channel_mse):
            ax_mse.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(channel_mse) * 0.02,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        plt.tight_layout()
        st.pyplot(fig_mse)
        plt.close(fig_mse)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — Steganalysis
# ═════════════════════════════════════════════════════════════════════════════
with tab_stega:
    st.subheader("Basic Statistical Steganalysis")
    st.markdown(
        "Upload **one or two images** to run:\n"
        "- Pixel intensity histogram comparison\n"
        "- LSB bit-plane visualisation\n"
        "- Chi-square Pairs-of-Values test"
    )

    sa_c1, sa_c2 = st.columns(2)
    with sa_c1:
        sa_img_a = st.file_uploader(
            "Image A (e.g. clean cover / suspect image)",
            type=["png", "bmp", "tiff", "tif"],
            key="sa_a",
        )
    with sa_c2:
        sa_img_b = st.file_uploader(
            "Image B (e.g. stego image — optional, for comparison)",
            type=["png", "bmp", "tiff", "tif"],
            key="sa_b",
        )

    if st.button("Analyse Images", type="primary", key="btn_analyse"):
        if sa_img_a is None:
            st.error("Please upload at least Image A.")
            st.stop()

        img_a = Image.open(sa_img_a).convert("RGB")
        arr_a = np.array(img_a, dtype=np.uint8)
        has_b = sa_img_b is not None
        if has_b:
            img_b = Image.open(sa_img_b).convert("RGB")
            arr_b = np.array(img_b, dtype=np.uint8)

        # ── Section 1: Histograms ─────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 1. Pixel Intensity Histograms")
        st.markdown(
            "Histograms show the distribution of colour values across all pixels. "
            "LSB embedding subtly equalises adjacent-value pairs — this is often "
            "invisible here but becomes clear in the chi-square test below."
        )

        ch_names = ("Red", "Green", "Blue")
        ch_colors = ("#e74c3c", "#2ecc71", "#3498db")

        fig_hist, axes_hist = plt.subplots(1, 3, figsize=(16, 4))
        for i, (ch, col) in enumerate(zip(ch_names, ch_colors)):
            axes_hist[i].hist(
                arr_a[:, :, i].flatten(),
                bins=256,
                range=(0, 255),
                color=col,
                alpha=0.7,
                label="Image A",
                density=True,
            )
            if has_b:
                axes_hist[i].hist(
                    arr_b[:, :, i].flatten(),
                    bins=256,
                    range=(0, 255),
                    color="grey",
                    alpha=0.5,
                    label="Image B",
                    density=True,
                )
            axes_hist[i].set_title(f"{ch} channel")
            axes_hist[i].set_xlabel("Intensity (0–255)")
            axes_hist[i].set_ylabel("Density")
            axes_hist[i].legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig_hist)
        plt.close(fig_hist)

        # ── Section 2: LSB Bit-Plane ──────────────────────────────────────
        st.markdown("---")
        st.markdown("### 2. LSB Bit-Plane Visualisation")
        st.markdown(
            "The LSB bit-plane extracts only the least-significant bit of each pixel "
            "channel (displayed as black = 0, white = 1). "
            "A **clean** image shows recognisable structure (edges, gradients). "
            "A **stego** image shows random noise — the message has replaced the "
            "natural bit pattern."
        )

        lsb_col_a, lsb_col_b = st.columns(2)
        with lsb_col_a:
            lsb_a = ((arr_a[:, :, 0] & 1) * 255).astype(np.uint8)
            st.image(
                Image.fromarray(lsb_a, "L"),
                caption="Image A — LSB plane (R channel)",
                use_container_width=True,
            )
        if has_b:
            with lsb_col_b:
                lsb_b = ((arr_b[:, :, 0] & 1) * 255).astype(np.uint8)
                st.image(
                    Image.fromarray(lsb_b, "L"),
                    caption="Image B — LSB plane (R channel)",
                    use_container_width=True,
                )

        # ── Section 3: Chi-Square Test ────────────────────────────────────
        st.markdown("---")
        st.markdown("### 3. Chi-Square Pairs-of-Values (PoV) Test")
        st.markdown(
            "For each intensity pair {2k, 2k+1}, we test whether the two values "
            "occur at equal frequency — the fingerprint of LSB substitution. "
            "A low p-value (< 0.05) strongly suggests hidden data."
        )

        chi2_a, p_a, pairs_a = chi_square_lsb(img_a)

        # Result cards
        r1, r2, r3 = st.columns(3)
        r1.metric("χ² statistic (A)", f"{chi2_a:.2f}")
        r2.metric("p-value (A)", f"{p_a:.4f}")
        verdict_a = "🟢 Likely Clean" if p_a < 0.05 else "🔴 Likely Stego"
        r3.metric("Verdict (A)", verdict_a)

        if has_b:
            chi2_b, p_b, pairs_b = chi_square_lsb(img_b)
            rb1, rb2, rb3 = st.columns(3)
            rb1.metric("χ² statistic (B)", f"{chi2_b:.2f}")
            rb2.metric("p-value (B)", f"{p_b:.4f}")
            verdict_b = "🟢 Likely Clean" if p_b < 0.05 else "🔴 Likely Stego"
            rb3.metric("Verdict (B)", verdict_b)

        # Per-pair chi² contribution chart
        fig_chi, ax_chi = plt.subplots(figsize=(13, 3))
        ax_chi.bar(range(128), pairs_a, color="steelblue", width=1.0, label="Image A", alpha=0.8)
        if has_b:
            ax_chi.bar(range(128), pairs_b, color="orange", width=1.0, label="Image B", alpha=0.5)
        ax_chi.axhline(
            3.84,
            color="red",
            linestyle="--",
            linewidth=1.2,
            label="α=0.05 per-pair threshold (χ²=3.84)",
        )
        ax_chi.set_xlabel("Value-pair index k   (pair = {2k, 2k+1})")
        ax_chi.set_ylabel("χ² contribution")
        ax_chi.set_title("Per-pair χ² contributions across the 0–255 intensity range")
        ax_chi.legend(fontsize=9)
        plt.tight_layout()
        st.pyplot(fig_chi)
        plt.close(fig_chi)

        st.markdown(f"""
**Interpretation:**
- Aggregate χ² (A) = **{chi2_a:.1f}**,  p = **{p_a:.4f}**  → {verdict_a}
- The horizontal red dashed line marks the per-pair significance threshold (χ²=3.84, α=0.05).
- A **high** χ² (low p-value) means value pairs are unequal — consistent with a natural image.
- A **low** χ² (high p-value) means pairs have been equalised — the hallmark of LSB steganography.
""")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 4 — Theory & Limitations
# ═════════════════════════════════════════════════════════════════════════════
with tab_theory:
    st.markdown(r"""
## LSB Image Steganography — Theory & Limitations

---

### 1.  How LSB Embedding Works

Every pixel in an RGB image is stored as three bytes: **R**, **G**, **B**,
each in the range 0–255.  The *least-significant bit* (LSB) contributes only
**1/255 ≈ 0.4 %** to the channel value; flipping it changes the colour by at
most ±1 — a difference completely invisible to the human visual system.

**Embedding algorithm (step by step):**

1. Append a sentinel **delimiter** to the secret message and encode the whole
   payload to UTF-8 bytes, then to a flat binary string of '0'/'1' characters.
2. Flatten the cover image's RGB array to a 1-D byte array (channel by channel,
   pixel by pixel, left→right top→bottom).
3. For each message bit `b` at position `i`:
   ```
   pixel_array[i] = (pixel_array[i] & 0xFE) | b
   ```
   The AND with `0xFE` (= `11111110₂`) clears the LSB; the OR inserts the
   desired bit.
4. Reshape the modified byte array back to the original H×W×3 shape and save
   as a **lossless PNG**.

**Capacity:** An image with H×W pixels can store up to `H × W × 3` bits,
or roughly `H × W × 3 / 8` bytes of payload.  A 1920×1080 RGB image holds
≈ **777 kB** of hidden data.

---

### 2.  How LSB Extraction Works

1. Read the stego image into a byte array in the same raster order.
2. Extract the LSB of every byte:
   ```
   bit = pixel_array[i] & 1
   ```
3. Accumulate bits into 8-bit groups and decode as UTF-8 characters.
4. After each character, test whether the growing string ends with the
   delimiter.  If so, strip it and return the recovered message.

---

### 3.  Distortion Metrics

| Metric | Formula | Meaning |
|--------|---------|---------|
| **MSE** | (1/N) · Σ(xᵢ − x̂ᵢ)² | Average squared pixel error.  0 = identical. |
| **PSNR** | 10 · log₁₀(255² / MSE) | Quality in dB.  > 40 dB is visually lossless. |

LSB steganography with a uniformly random message produces
**PSNR ≈ 51 dB**, far above the ~30 dB perceptual threshold.

---

### 4.  How the Chi-Square Steganalysis Works

Natural images contain pixel values whose histogram is shaped by real-world
scene statistics.  Adjacent value pairs {2k, 2k+1} occur at *unequal*
frequencies.

When LSB substitution embeds a message, it maps every embedded `0` to an
even value and every `1` to an odd value.  For a long or pseudo-random
message this **equalises** the pair frequencies.

**The test computes, for each pair k = 0 … 127:**

    χ²ₖ = [(n₂ₖ − n̄)² + (n₂ₖ₊₁ − n̄)²] / n̄,   where n̄ = (n₂ₖ + n₂ₖ₊₁) / 2

The aggregate Σ χ²ₖ follows a χ²(128) distribution under the null hypothesis
that pairs have equal frequencies (i.e. the stego hypothesis).
A **low p-value (< 0.05)** rejects that hypothesis → the image is likely **clean**.
A **high p-value** means we cannot reject equal-pair frequencies → likely **stego**.

---

### 5.  Limitations of LSB Steganography

| Attack / Weakness | Why it breaks LSB |
|---|---|
| **JPEG re-compression** | DCT quantisation destroys individual LSBs.  Even one save-as-JPEG obliterates the message entirely. |
| **Cropping or resizing** | Shifts or resamples pixels; the delimiter is never found and all extracted bits are garbage. |
| **Colour quantisation** | Reducing to a palette or fewer bits-per-channel wipes the LSB layer. |
| **Statistical steganalysis (PoV/chi-square)** | The frequency-equalisation fingerprint is detectable with high accuracy when ≥ 20 % of the image is filled. |
| **Visual LSB-plane inspection** | A stego image's LSB plane looks like white noise; a clean image has structured edges.  Trivial to detect manually. |
| **No confidentiality** | Anyone who knows the algorithm can extract the message.  Always **encrypt the payload** (e.g. AES-256-GCM) before embedding. |
| **Fixed sequential embedding** | Starting from pixel (0,0) makes the message location predictable.  A password-seeded PRNG scrambles the embedding positions. |
| **No integrity / error correction** | A single flipped bit corrupts every subsequent byte.  The hidden message has no checksum. |
| **Capacity vs. detectability trade-off** | Higher payload fill → stronger chi-square signal.  Keeping fill ≤ 15 % significantly reduces detectability. |

---

### 6.  Improving Security

1. **Encrypt first** — pass the payload through AES-256-GCM with a strong key
   before embedding.  Extracted noise looks the same whether it is ciphertext
   or a hidden message.
2. **Scatter bits pseudo-randomly** — derive a sequence of pixel positions from
   a password-based KDF (e.g. Argon2 → seed a CSPRNG).  This defeats the
   PoV chi-square test because pairs are no longer systematically equalised.
3. **Limit capacity** — embed only what you need; smaller payloads leave a
   weaker statistical footprint.
4. **Use transform-domain methods** — JSteg, F5, or Outguess embed in DCT
   coefficients and survive JPEG compression; adaptive methods (HUGO, WOW)
   minimise distortion in textured regions where changes are hardest to detect.
5. **Authenticate the stego image** — a detached HMAC over the file prevents
   undetected tampering that would corrupt the payload.
""")


# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Built with Streamlit · Pillow · NumPy · SciPy · Matplotlib  |  "
    "For educational and authorised security-research use only."
)
