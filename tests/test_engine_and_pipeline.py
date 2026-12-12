"""
Comprehensive automated test suite for Handwriting Automator (v2.4.0).
Compatible with both `pytest` and `python -m unittest discover -s tests`.
"""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_render_module():
    spec = importlib.util.spec_from_file_location("render_mod_v24", str(REPO_ROOT / "3_render_on_template.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_ruled_page(
    w: int = 1200,
    h: int = 1600,
    side: str = "left",
    red_left_x: int | None = None,
    red_right_x: int | None = None,
    with_printed_date: bool = True,
) -> np.ndarray:
    """Generates a realistic ruled notebook page BGR array for geometry tests."""
    img = np.full((h, w, 3), (238, 243, 245), dtype=np.uint8)  # warm cream paper (BGR)
    # Dark spiral binding on right (left page) or left (right page)
    if side == "left":
        img[:, int(w * 0.90):] = (42, 44, 48)
    else:
        img[:, :int(w * 0.10)] = (42, 44, 48)

    # Top header double rule
    hdr_y = int(h * 0.105)
    cv2.line(img, (20, hdr_y), (w - 20, hdr_y), (185, 175, 165), 2)
    cv2.line(img, (20, hdr_y + 6), (w - 20, hdr_y + 6), (185, 175, 165), 1)
    if with_printed_date:
        dx = int(w * 0.12) if side == "left" else int(w * 0.18)
        cv2.putText(img, "Date", (dx, hdr_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (85, 85, 95), 2)

    # Horizontal ruled lines
    spacing = max(36, int(h / 28))
    for y in range(int(h * 0.145), int(h * 0.92), spacing):
        cv2.line(img, (20, y), (w - 20, y), (205, 192, 182), 2)

    # Optional red/pink vertical margin rules (BGR -> high R, lower G/B)
    if red_left_x is not None:
        cv2.line(img, (red_left_x, 0), (red_left_x, h), (150, 145, 222), 3)
    if red_right_x is not None:
        cv2.line(img, (red_right_x, 0), (red_right_x, h), (150, 145, 222), 3)

    return img


def _populate_minimal_glyphs(glyph_dir: Path):
    """Creates minimal crisp RGBA glyphs so AuthenticHandwritingEngine can render words."""
    for sub in ("upper", "lower", "digits", "symbols"):
        (glyph_dir / sub).mkdir(parents=True, exist_ok=True)

    def _draw_char(path: Path, ch: str, w: int = 44, h: int = 64, desc: bool = False):
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        if desc:
            dr.ellipse((8, 6, w - 8, int(h * 0.56)), outline=(32, 75, 215, 235), width=4)
            dr.line((w - 10, 10, w - 10, h - 4), fill=(32, 75, 215, 235), width=4)
        else:
            dr.rectangle((8, 6, w - 8, h - 6), outline=(32, 75, 215, 235), width=4)
            dr.line((8, h // 2, w - 8, h // 2), fill=(32, 75, 215, 235), width=3)
        im.save(str(path))

    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        _draw_char(glyph_dir / "upper" / f"{ch}.png", ch, w=44, h=64)
    for ch in "abcdefghijklmnopqrstuvwxyz":
        is_d = ch in "gjpqy"
        _draw_char(glyph_dir / "lower" / f"{ch}.png", ch, w=36, h=74 if is_d else 44, desc=is_d)
    for d in "0123456789":
        _draw_char(glyph_dir / "digits" / f"{d}.png", d, w=38, h=58)
    for stem in ("dot", "comma", "minus", "slash", "colon", "plus", "equal", "lparen", "rparen"):
        _draw_char(glyph_dir / "symbols" / f"{stem}.png", stem, w=20, h=20)


class TestModularEngineAndTemplateFixes(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hw_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_modular_imports_and_backward_compat_reexports(self):
        from engine import doc_parser, image_io, page_effects, template_analyzer

        r3 = _load_render_module()
        self.assertIs(r3.load_rgb_pil, image_io.load_rgb_pil)
        self.assertIs(r3.analyze_template_profile, template_analyzer.analyze_template_profile)
        self.assertIs(r3.extract_document_items, doc_parser.extract_document_items)
        self.assertIs(r3.draw_page_number, page_effects.draw_page_number)

    def test_unicode_path_and_exif_rotation(self):
        from engine.image_io import load_bgr_image, load_rgb_pil
        from engine.template_analyzer import analyze_template_profile

        # Create a 1600x1200 landscape JPEG with EXIF Orientation=6 (90° CW -> portrait 1200x1600)
        upright_bgr = _make_synthetic_ruled_page(w=1200, h=1600, side="left")
        # Rotate 90° CCW before saving so EXIF Orientation=6 restores it upright (1200x1600)
        rotated_rgb = cv2.cvtColor(cv2.rotate(upright_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE), cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(rotated_rgb)
        exif = pil_im.getexif()
        exif[0x0112] = 6  # Rotate 90 CW

        uni_dir = self.tmp / "مجلد_日本語_ñ"
        uni_dir.mkdir(parents=True, exist_ok=True)
        uni_path = uni_dir / "left_шаблон_ñ.jpg"
        pil_im.save(str(uni_path), format="JPEG", exif=exif.tobytes(), quality=94)

        loaded_pil = load_rgb_pil(uni_path)
        self.assertEqual(loaded_pil.size, (1200, 1600))

        loaded_bgr = load_bgr_image(uni_path)
        self.assertEqual(loaded_bgr.shape[:2], (1600, 1200))

        prof = analyze_template_profile(uni_path, page_side="left")
        self.assertEqual(prof.image_width, 1200)
        self.assertEqual(prof.image_height, 1600)
        self.assertGreaterEqual(len(prof.ruled_lines), 15)

    def test_red_margin_line_detection_and_overrides(self):
        from engine.template_analyzer import (
            _detect_red_margin_lines,
            analyze_template_profile,
            clear_template_margin_override,
            save_template_margin_override,
        )

        # Left page with a printed red vertical margin rule at x=210 (17.5% of 1200)
        bgr = _make_synthetic_ruled_page(w=1200, h=1600, side="left", red_left_x=210)
        rl, rr = _detect_red_margin_lines(bgr)
        self.assertIsNotNone(rl)
        self.assertAlmostEqual(rl, 210, delta=12)
        self.assertIsNone(rr)

        tpl_p = self.tmp / "left_red_rule.jpg"
        Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(str(tpl_p), quality=95)

        prof_auto = analyze_template_profile(tpl_p, page_side="left")
        self.assertGreater(prof_auto.left_margin, 210)
        self.assertFalse(prof_auto.has_margin_override)

        # Save custom override + skip_top_lines
        save_template_margin_override(self.tmp, tpl_p.name, left_pct=22.0, right_pct=78.0, skip_top_lines=3)
        prof_ov = analyze_template_profile(tpl_p, page_side="left", apply_overrides=True)
        self.assertTrue(prof_ov.has_margin_override)
        self.assertAlmostEqual(prof_ov.left_margin, int(round(1200 * 0.22)), delta=2)
        self.assertAlmostEqual(prof_ov.right_margin, int(round(1200 * 0.78)), delta=2)
        self.assertEqual(prof_ov.skip_top_lines, 3)

        # Reset override restores auto detection
        clear_template_margin_override(self.tmp, tpl_p.name)
        prof_reset = analyze_template_profile(tpl_p, page_side="left", apply_overrides=True)
        self.assertFalse(prof_reset.has_margin_override)
        self.assertEqual(prof_reset.skip_top_lines, 0)

    def test_template_prefix_collision_fix_and_discovery(self):
        from engine.template_analyzer import classify_template_role, discover_templates
        from gui.backend import AppBackend

        self.assertEqual(AppBackend._strip_conflicting_template_prefix("right_page.jpg", "left_"), "left_page.jpg")
        self.assertEqual(AppBackend._strip_conflicting_template_prefix("left_right_sheet.png", "right_"), "right_sheet.png")
        self.assertEqual(AppBackend._strip_conflicting_template_prefix("cover_page_p1.jpg", "left_"), "left_page.jpg")
        self.assertEqual(AppBackend._strip_conflicting_template_prefix("cover_page_notes.jpg", "left_"), "left_notes.jpg")
        self.assertEqual(AppBackend._strip_conflicting_template_prefix("right.jpg", "left_"), "left_page.jpg")

        self.assertEqual(classify_template_role(Path("left_right_page.jpg")), "left")
        self.assertEqual(classify_template_role(Path("cover_page_left.jpg")), "cover")

        tdir = self.tmp / "tpls"
        tdir.mkdir()
        for nm in ("left_page.jpg", "right_page.jpg", "left_right_legacy.jpg", "cover_page_1.jpg"):
            (tdir / nm).write_bytes(b"stub")
        lefts, rights = discover_templates(tdir)
        left_names = {p.name for p in lefts}
        right_names = {p.name for p in rights}
        self.assertIn("left_right_legacy.jpg", left_names)
        self.assertNotIn("left_right_legacy.jpg", right_names)
        self.assertNotIn("cover_page_1.jpg", left_names)
        self.assertNotIn("cover_page_1.jpg", right_names)

    def test_dynamic_date_and_page_numbers_on_custom_resolution(self):
        from engine.page_effects import draw_page_number
        from engine.template_analyzer import (
            analyze_template_profile,
            compute_dynamic_date_coords,
            compute_dynamic_page_number_coords,
        )

        r3 = _load_render_module()
        gdir = self.tmp / "glyphs"
        _populate_minimal_glyphs(gdir)
        eng = r3.AuthenticHandwritingEngine(glyph_base_dir=gdir, pen_color="blue")

        for side, dims in [("left", (1080, 1440)), ("right", (1600, 2100))]:
            w, h = dims
            bgr = _make_synthetic_ruled_page(w=w, h=h, side=side, with_printed_date=True)
            tp = self.tmp / f"custom_notebook_{side}_{w}.jpg"
            Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(str(tp), quality=95)
            prof = analyze_template_profile(tp, page_side=side)
            page_arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).copy()
            before = page_arr.copy()

            dx, dy, d_cap_h = compute_dynamic_date_coords(page_arr, prof, page_side=side)
            self.assertGreaterEqual(dx, 10)
            self.assertLess(dx, prof.right_margin)
            self.assertGreater(dy, 10)
            self.assertLess(dy, prof.ruled_lines[0])
            self.assertGreaterEqual(d_cap_h, 18)

            hx, hy, h_cap_h = compute_dynamic_page_number_coords(
                page_arr, prof, page_side=side, has_date=True, date_x=dx
            )
            self.assertGreaterEqual(hx, 0)
            self.assertLess(hx, w)
            self.assertGreater(hy, 10)

            draw_page_number(page_arr, eng, page_num=3, page_side=side, t_name=tp.name, prof=prof, has_date=True, date_x=dx)
            diff_px = int(np.count_nonzero(np.abs(page_arr.astype(int) - before.astype(int)) > 10))
            self.assertGreater(diff_px, 40, f"Expected visible page number ink on {tp.name}")

    def test_calibration_baseline_metrics_saved_and_loaded(self):
        import setup_glyphs as sg

        # Render synthetic canonical calibration sheet with 4 corner fiducials and a descender 'g'
        sheet = np.full((sg.CANON_H, sg.CANON_W, 3), 255, dtype=np.uint8)
        half = sg.FIDUCIAL_SIZE // 2
        for cx, cy in sg.FIDUCIAL_CENTERS:
            cv2.rectangle(sheet, (int(cx - half), int(cy - half)), (int(cx + half), int(cy + half)), (0, 0, 0), -1)

        cells = sg.build_calibration_cells()
        g_idx = next(i for i, c in enumerate(cells) if c[1] == "lower" and c[2] == "g")
        bx, by, bw, bh = sg.get_cell_rect(g_idx)
        base_y = by + int(bh * 0.68)
        # Draw oval above base_y and tail dropping clearly below base_y
        cv2.circle(sheet, (bx + bw // 2, base_y - 24), 20, (190, 65, 25), 5)
        cv2.line(sheet, (bx + bw // 2 + 18, base_y - 36), (bx + bw // 2 + 18, base_y + 38), (190, 65, 25), 5)

        a_idx = next(i for i, c in enumerate(cells) if c[1] == "upper" and c[2] == "A")
        ax, ay, aw, ah = sg.get_cell_rect(a_idx)
        cv2.line(sheet, (ax + 40, ay + int(ah * 0.68)), (ax + aw // 2, ay + 28), (190, 65, 25), 5)
        cv2.line(sheet, (ax + aw // 2, ay + 28), (ax + aw - 40, ay + int(ah * 0.68)), (190, 65, 25), 5)

        photo_p = self.tmp / "cal_sheet.png"
        cv2.imwrite(str(photo_p), sheet)
        gdir = self.tmp / "out_glyphs"
        cnt = sg.extract_glyphs_from_photo(photo_p, glyph_dir=gdir, preview_out=None)
        self.assertGreaterEqual(cnt, 2)

        metrics_p = gdir / "glyph_metrics.json"
        self.assertTrue(metrics_p.exists())
        gm = json.loads(metrics_p.read_text(encoding="utf-8"))
        self.assertIn("lower/g", gm)
        self.assertLess(gm["lower/g"]["baseline_ratio"], 0.85)
        self.assertGreater(gm["lower/g"]["baseline_ratio"], 0.35)

        r3 = _load_render_module()
        eng = r3.AuthenticHandwritingEngine(glyph_base_dir=gdir)
        self.assertIn("lower/g", eng.calibrated_glyph_metrics)

    def test_document_parser_math_and_blocks(self):
        from engine.doc_parser import extract_document_items

        md = self.tmp / "sample.md"
        md.write_text(
            "# Graph Algorithms\n\n"
            "Water is H_2O, complexity is O(n^2), arch is x86_64.\n\n"
            "| Algo | Time |\n| --- | --- |\n| BFS | O(V+E) |\n\n"
            "```python\nx = 1\n```\n",
            encoding="utf-8",
        )
        items = extract_document_items(md, diagram_mode="auto")
        kinds = [it["type"] for it in items]
        self.assertIn("text", kinds)
        self.assertIn("diagram", kinds)
        self.assertIn("code", kinds)

        r3 = _load_render_module()
        self.assertIsNotNone(r3.AuthenticHandwritingEngine._tokenize_math_segments("H_2SO_4"))
        self.assertIsNone(r3.AuthenticHandwritingEngine._tokenize_math_segments("x86_64"))

    def test_freeform_no_printer_paper_extraction(self):
        import setup_glyphs as sg

        # Synthetic lined notebook photo (with left spiral + red vertical rule + horizontal lines, NO 4 corner squares)
        w, h = 1800, 1400
        page = _make_synthetic_ruled_page(w=w, h=h, side="right", red_left_x=230, with_printed_date=False)
        row_ys = [280, 440, 600, 760, 920, 1080]
        for r_idx, row_str in enumerate(sg.FREEFORM_ALPHABET_ROWS):
            tokens = row_str.split()
            x_cur = 300
            step = (w - 420) // max(1, len(tokens))
            y_base = row_ys[r_idx]
            for tok in tokens:
                cv2.putText(
                    page,
                    tok,
                    (x_cur, y_base),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.55,
                    (180, 58, 24),  # royal blue pen ink (BGR)
                    4,
                    cv2.LINE_AA,
                )
                x_cur += step

        photo_p = self.tmp / "freeform_notebook_alphabet.jpg"
        cv2.imwrite(str(photo_p), page)
        gdir = self.tmp / "freeform_glyphs"
        cnt = sg.extract_glyphs_from_photo(photo_p, glyph_dir=gdir, allow_freeform=True, preview_out=None)
        self.assertGreaterEqual(cnt, 60)
        for rel in ("upper/A.png", "upper/Z.png", "lower/a.png", "lower/g.png", "lower/z.png", "digits/0.png", "digits/9.png", "symbols/plus.png"):
            self.assertTrue((gdir / rel).exists(), f"Missing extracted glyph: {rel}")
        self.assertTrue((gdir / "glyph_metrics.json").exists())

    def test_elastic_warp_slant_shear_pressure_and_rhythm_metrics(self):
        from engine.page_effects import (
            apply_elastic_micro_warp,
            apply_pen_pressure_modulation,
            apply_slant_shear,
        )
        import setup_glyphs as sg

        gdir = self.tmp / "glyphs_real"
        _populate_minimal_glyphs(gdir)

        # Verify stroke realism helpers produce crisp, non-empty RGBA outputs
        sample = Image.open(gdir / "lower" / "e.png").convert("RGBA")
        w_im = apply_elastic_micro_warp(sample, strength=1.1)
        s_im = apply_slant_shear(sample, slant_deg=6.5)
        p_im = apply_pen_pressure_modulation(sample)
        for out_im in (w_im, s_im, p_im):
            self.assertGreater(out_im.width, 4)
            self.assertGreater(out_im.height, 4)
            self.assertGreater(int(np.count_nonzero(np.array(out_im)[:, :, 3] > 30)), 20)

        # Verify work harvester writes extended offline rhythm metrics to style_profile.json
        raw_dir = self.tmp / "raw_work"
        raw_dir.mkdir()
        work_pg = np.full((900, 1400, 3), (242, 245, 248), dtype=np.uint8)
        for li, txt in enumerate([
            "The quick brown fox jumps over the lazy dog",
            "Natural handwriting has subtle slant and spacing",
            "Context kerning improves flow between letters",
        ]):
            cv2.putText(work_pg, txt, (120, 220 + li * 160), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (175, 55, 25), 3, cv2.LINE_AA)
        cv2.imwrite(str(raw_dir / "work_sample.png"), work_pg)

        prof = sg.harvest_samples_from_work(raw_dir, glyph_dir=gdir)
        for k in ("slant_deg", "word_spacing_mult", "letter_tightness_mult", "baseline_drift_px", "x_height_ratio"):
            self.assertIn(k, prof)

        r3 = _load_render_module()
        eng = r3.AuthenticHandwritingEngine(glyph_base_dir=gdir, pen_color="blue")
        self.assertGreater(eng.calibrated_letter_tightness, 0.7)
        self.assertGreater(eng.calibrated_baseline_drift, 0.4)

        # Verify two renders of the same word with jitter=True are NOT pixel-identical clones
        im1, _ = eng.render_word("letter", target_cap_height=72, jitter=True, fatigue_slant=2.5)
        im2, _ = eng.render_word("letter", target_cap_height=72, jitter=True, fatigue_slant=2.5)
        same_shape = (im1.size == im2.size)
        is_identical = same_shape and np.array_equal(np.array(im1), np.array(im2))
        self.assertFalse(is_identical, "Elastic warp + pressure modulation should prevent identical word clones")


class TestSecurityProgressDaemonAndOptionB(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hw_sec_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_secret_store_and_gemini_header(self):
        from gui.api_helper import call_text_or_vision
        from gui.backend import AppBackend
        from gui.secret_store import load_api_key, protect_secret, save_api_key, unprotect_secret

        raw_key = "AIzaSy-TEST-SECRET-KEY-98765"
        tok = protect_secret(raw_key)
        self.assertNotIn(raw_key, tok)
        self.assertEqual(unprotect_secret(tok), raw_key)

        cache_d = self.tmp / ".cache"
        save_api_key(cache_d, raw_key)
        self.assertEqual(load_api_key(cache_d), raw_key)

        # AppBackend migrates legacy plaintext api_key out of gui_config.json
        ws = self.tmp / "ws"
        (ws / ".cache").mkdir(parents=True, exist_ok=True)
        (ws / ".cache" / "gui_config.json").write_text(
            json.dumps({"api_provider": "gemini", "api_key": raw_key}),
            encoding="utf-8",
        )
        backend = AppBackend(workspace=ws, app_root=ws)
        self.assertEqual(backend.config["api_key"], raw_key)
        on_disk = json.loads((ws / ".cache" / "gui_config.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk.get("api_key", ""), "")

        # Gemini call must pass x-goog-api-key header and NEVER expose ?key= in URL
        captured = {}

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps({"candidates": [{"content": {"parts": [{"text": "OK"}]}}]}).encode("utf-8")

        def _fake_urlopen(req, timeout=45):
            captured["url"] = req.full_url
            captured["headers"] = {k.lower(): v for k, v in req.header_items()}
            return _FakeResp()

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            reply = call_text_or_vision("gemini", raw_key, "gemini-2.5-flash", "Say OK")
        self.assertEqual(reply, "OK")
        self.assertNotIn("key=", captured["url"])
        self.assertEqual(captured["headers"].get("x-goog-api-key"), raw_key)

    def test_progress_parser_chunked_stream_and_posix_killpg(self):
        from gui.proc_runner import kill_process_tree, parse_progress_line, run_command_streaming

        p1 = parse_progress_line("Writing Document:  65%|######    | 26/40 [00:08<00:04, 3.12item/s]")
        self.assertIsNotNone(p1)
        self.assertEqual(p1[0], 65)
        self.assertIn("ETA 00:04", p1[1])

        p2 = parse_progress_line("  - [Page 3/4] Saved Page Image: page_003.png")
        self.assertEqual(p2, (75, "Page 3/4 (75%)"))

        p3 = parse_progress_line("Epoch 20/80 loss=0.12")
        self.assertEqual(p3, (25, "Epoch 20/80 (25%)"))

        logs = []
        progs = []
        py_snippet = (
            "import sys\n"
            "sys.stdout.write('Writing Document:  50%|#####| 5/10 [00:01<00:01]\\r')\n"
            "sys.stdout.flush()\n"
            "sys.stdout.write('Hello UTF-8: café 日本語\\n')\n"
            "sys.stdout.write('  - [Page 2/2] Done\\n')\n"
            "sys.stdout.flush()\n"
        )
        rc = run_command_streaming(
            [sys.executable, "-u", "-c", py_snippet],
            cwd=self.tmp,
            env=dict(os.environ),
            log=logs.append,
            register_proc=lambda _p: None,
            on_progress=lambda pct, det: progs.append((pct, det)),
        )
        self.assertEqual(rc, 0)
        self.assertTrue(any("café 日本語" in ln for ln in logs))
        self.assertTrue(any(pct == 50 for pct, _ in progs))
        self.assertTrue(any(pct == 100 for pct, _ in progs))

        # Verify POSIX killpg branch cleanly via mocks
        fake_proc = mock.MagicMock()
        fake_proc.pid = 42424
        fake_proc.poll.side_effect = [None, 0]
        with mock.patch("gui.proc_runner.sys.platform", "linux"), \
             mock.patch("os.getpgid", create=True, return_value=42424), \
             mock.patch("os.killpg", create=True) as mk_killpg:
            ok = kill_process_tree(fake_proc)
        self.assertTrue(ok)
        mk_killpg.assert_called_once()

    def test_persistent_preview_daemon_isolated_from_active_proc(self):
        from gui.backend import AppBackend

        ws = self.tmp / "preview_ws"
        ws.mkdir()
        # Copy minimal scripts + engine package into isolated workspace
        shutil.copy2(REPO_ROOT / "3_render_on_template.py", ws / "3_render_on_template.py")
        shutil.copytree(REPO_ROOT / "engine", ws / "engine")
        _populate_minimal_glyphs(ws / "data" / "user_glyphs")
        (ws / "data" / "blank_templates").mkdir(parents=True, exist_ok=True)
        bgr = _make_synthetic_ruled_page(w=1000, h=1400, side="right")
        Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(str(ws / "data" / "blank_templates" / "right_page.jpg"))

        backend = AppBackend(workspace=ws, app_root=ws)
        sentinel_proc = object()
        backend._active_proc = sentinel_proc
        backend._cancel_requested = True
        try:
            out1 = backend.render_preview_strip(
                preview_line="Hello world O(n^2)",
                preview_out=ws / ".cache" / "strip1.png",
                pen_color="blue",
            )
            self.assertIsNotNone(out1)
            self.assertTrue(out1.exists())
            # Must NOT touch _active_proc or _cancel_requested!
            self.assertIs(backend._active_proc, sentinel_proc)
            self.assertTrue(backend._cancel_requested)

            # Second call reuses the warm daemon cleanly
            out2 = backend.render_preview_strip(
                preview_line="Second warm drag",
                preview_out=ws / ".cache" / "strip2.png",
                pen_color="black",
            )
            self.assertIsNotNone(out2)
            self.assertTrue(out2.exists())
        finally:
            backend._active_proc = None
            backend.shutdown_preview_daemon()

    def test_option_b_val_mse_non_cuda_generator_safe(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in Option-A-only test environment")

        import evaluate_option_b as eval_b

        img_p = self.tmp / "word_1.png"
        Image.new("RGB", (120, 48), (245, 245, 245)).save(str(img_p))

        class _DummyLatent:
            def __init__(self):
                self.latent_dist = mock.MagicMock(mean=torch.zeros((1, 4, 8, 32)))

        class _DummySynth:
            _loaded = True
            _device = "cpu"
            _style_images = torch.zeros((1, 5, 3, 64, 256))
            _style_features = None

            def _vae_encode(self, x):
                return _DummyLatent()

            def __init__(self):
                self._vae = mock.MagicMock(encode=self._vae_encode)
                self._tokenizer = lambda texts, **kw: torch.zeros((1, 40), dtype=torch.long)
                self._ddim = mock.MagicMock(add_noise=lambda lat, noise, t: lat + noise)
                self._unet = mock.MagicMock(side_effect=lambda noisy, *a, **kw: torch.zeros_like(noisy))

        mse = eval_b._compute_heldout_unet_mse(_DummySynth(), [("hello", img_p)])
        self.assertIsNotNone(mse)
        self.assertGreater(mse, 0.0)


class TestHeadlessPySide6GuiDialogs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        cls.qapp = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hw_gui_"))

    def tearDown(self):
        self.qapp.processEvents()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_glyph_inspector_quality_warnings_and_next_flagged(self):
        from PySide6.QtCore import QPoint
        from gui.backend import AppBackend
        from gui.views_collect import GlyphInspectorDialog

        ws = self.tmp / "ws_glyphs"
        backend = AppBackend(workspace=ws, app_root=ws)
        _populate_minimal_glyphs(ws / "data" / "user_glyphs")

        # Introduce 3 defects: missing 'A', faint 'B', wide multi-letter bleed 'G'
        (ws / "data" / "user_glyphs" / "upper" / "A.png").unlink()
        Image.new("RGBA", (40, 60), (32, 75, 215, 50)).save(str(ws / "data" / "user_glyphs" / "upper" / "B.png"))
        wide = Image.new("RGBA", (220, 48), (0, 0, 0, 0))
        ImageDraw.Draw(wide).rectangle((4, 4, 215, 44), fill=(32, 75, 215, 230))
        wide.save(str(ws / "data" / "user_glyphs" / "upper" / "G.png"))

        warnings = backend.inspect_glyph_quality()
        self.assertIn("upper/A", warnings)
        self.assertIn("upper/B", warnings)
        self.assertIn("upper/G", warnings)

        dlg = GlyphInspectorDialog(backend)
        try:
            self.assertFalse(dlg.next_warn_btn.isHidden())
            self.assertFalse(dlg.warn_lbl.isHidden())
            dlg._jump_next_flagged()
            self.assertEqual(dlg._cells[dlg._selected_idx][0], "B")
            # Draw on pad and save to fix 'B'
            dlg.pad._strokes.append((5, [QPoint(40, 30), QPoint(40, 120), QPoint(90, 90)]))
            dlg._save_pad_glyph()
            self.assertNotIn("upper/B", backend.inspect_glyph_quality())
            self.assertTrue((ws / "data" / "user_glyphs" / "glyph_metrics.json").exists())
        finally:
            dlg.close()
            dlg.deleteLater()
            self.qapp.processEvents()

    def test_template_margin_inspector_dialog_and_progress_bar(self):
        from gui.backend import AppBackend
        from gui.views_templates import TemplateMarginInspectorDialog
        from gui.widgets import AnimatedProgressBar

        ws = self.tmp / "ws_tpl"
        backend = AppBackend(workspace=ws, app_root=ws)
        bgr = _make_synthetic_ruled_page(w=1000, h=1400, side="left", red_left_x=170)
        tp = ws / "data" / "blank_templates" / "left_custom.jpg"
        Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(str(tp), quality=94)

        dlg = TemplateMarginInspectorDialog(backend, tp)
        try:
            dlg.left_spin.setValue(21.5)
            dlg.right_spin.setValue(80.0)
            dlg.skip_spin.setValue(2)
            dlg._save_margins()
            ov = backend.get_template_margin_overrides()
            self.assertIn("left_custom.jpg", ov)
            self.assertEqual(ov["left_custom.jpg"]["left_pct"], 21.5)
            self.assertEqual(ov["left_custom.jpg"]["right_pct"], 80.0)
            self.assertEqual(ov["left_custom.jpg"]["skip_top_lines"], 2)
            dlg._reset_auto()
            self.assertNotIn("left_custom.jpg", backend.get_template_margin_overrides())
        finally:
            dlg.close()
            dlg.deleteLater()
            self.qapp.processEvents()

        bar = AnimatedProgressBar()
        try:
            bar.start()
            bar.set_progress(45)
            self.assertEqual(bar._percent, 45)
            bar.repaint()
            bar.stop()
            self.assertIsNone(bar._percent)
        finally:
            bar.close()
            bar.deleteLater()
            self.qapp.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
