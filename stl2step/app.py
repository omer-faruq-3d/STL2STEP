"""Command line and window (tkinter) front end."""
import argparse
import os
import sys
import threading
import traceback


def _default_out(path):
    return os.path.splitext(path)[0] + ".step"


def run_cli(args):
    from .convert import convert, Options
    out = args.output or _default_out(args.input)
    opt = Options(tol=args.tol, merge=not args.no_merge, gap=args.gap, smooth_deg=args.angle,
                  max_seconds=args.max_seconds, sag=args.sag or None)
    opt.ideal, opt.ideal_angle, opt.ideal_dist = args.ideal, args.ideal_angle, args.ideal_dist
    opt.ideal_round, opt.ai = not args.no_round, args.ai
    rep = convert(args.input, out, opt, log=print)
    return 0 if rep["valid"] else 2


def ai_settings(parent):
    """Settings window for the optional AI service (OpenAI-compatible, Claude or Gemini)."""
    import tkinter as tk
    from tkinter import ttk, messagebox
    from . import ai

    cfg = ai.load_config()
    win = tk.Toplevel(parent)
    win.title("AI ayarlari")
    win.transient(parent)
    f = ttk.Frame(win, padding=12)
    f.pack(fill="both", expand=True)
    v_p = tk.StringVar(value=cfg.get("saglayici", "DeepSeek"))
    v_u = tk.StringVar(value=cfg.get("base_url", ""))
    v_m = tk.StringVar(value=cfg.get("model", ""))
    v_k = tk.StringVar(value=cfg.get("api_key", ""))

    def preset(_=None):
        kind, url, model = ai.PRESETS.get(v_p.get(), ("openai", "", ""))
        if url or model:                    # the "custom" entry keeps whatever was typed
            v_u.set(url)
            v_m.set(model)

    ttk.Label(f, text="Servis:").grid(row=0, column=0, sticky="w")
    cb = ttk.Combobox(f, textvariable=v_p, values=list(ai.PRESETS), state="readonly", width=28)
    cb.grid(row=0, column=1, sticky="w", pady=2)
    cb.bind("<<ComboboxSelected>>", preset)
    ttk.Label(f, text="Adres (base URL):").grid(row=1, column=0, sticky="w")
    ttk.Entry(f, textvariable=v_u, width=52).grid(row=1, column=1, sticky="we", pady=2)
    ttk.Label(f, text="Model:").grid(row=2, column=0, sticky="w")
    ttk.Entry(f, textvariable=v_m, width=52).grid(row=2, column=1, sticky="we", pady=2)
    ttk.Label(f, text="API anahtari:").grid(row=3, column=0, sticky="w")
    ttk.Entry(f, textvariable=v_k, width=52, show="*").grid(row=3, column=1, sticky="we", pady=2)
    note = ("Anahtar bu bilgisayarda duz metin olarak saklanir:\n%s\n"
            "Servise yalnizca kararsiz degisikliklerin kisa bir ozeti (kural, fark, kayma, parca boyutu) gider;\n"
            "mesh, geometri veya dosya adi gonderilmez. Model adlari zamanla degisebilir, gerekirse elle duzeltin.\n"
            "Claude: adres bos kalir; 'anthropic' paketi gerekir (.venv\\Scripts\\python.exe -m pip install anthropic).\n"
            "Anahtar bos birakilirsa ANTHROPIC_API_KEY ya da `ant auth login` oturumu kullanilir." % ai.config_path())
    ttk.Label(f, text=note, foreground="#555", justify="left").grid(row=4, column=0, columnspan=2, sticky="w", pady=(8, 8))
    status = ttk.Label(f, text="")
    status.grid(row=6, column=0, columnspan=2, sticky="w")

    def current():
        return dict(saglayici=v_p.get(), tur=ai.PRESETS.get(v_p.get(), ("openai",))[0], base_url=v_u.get().strip(),
                    model=v_m.get().strip(), api_key=v_k.get().strip())

    def do_test():
        status.config(text="Deneniyor...")
        win.update_idletasks()
        ok, msg = ai.test(current())
        status.config(text=msg[:160])

    def do_save():
        try:
            ai.save_config(current())
            win.destroy()
        except OSError as e:
            messagebox.showerror("AI ayarlari", "Kaydedilemedi: %s" % e)

    bar = ttk.Frame(f)
    bar.grid(row=5, column=0, columnspan=2, sticky="w")
    ttk.Button(bar, text="Baglantiyi dene", command=do_test).pack(side="left")
    ttk.Button(bar, text="Kaydet", command=do_save).pack(side="left", padx=6)
    ttk.Button(bar, text="Vazgec", command=win.destroy).pack(side="left")
    if os.environ.get("STL2STEP_GUI_TEST"):
        win.after(300, win.destroy)
    return win


def run_gui(prefill=None):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    root = tk.Tk()
    root.title("STL -> STEP")
    root.geometry("860x700")
    frm = ttk.Frame(root, padding=10)
    frm.pack(fill="both", expand=True)

    v_in = tk.StringVar(value=prefill or "")
    v_out = tk.StringVar(value=_default_out(prefill) if prefill else "")
    v_tol = tk.StringVar(value="0.01")
    v_merge = tk.BooleanVar(value=True)
    v_gap = tk.StringVar(value="0.0")
    v_angle = tk.StringVar(value="32")
    v_sag = tk.StringVar(value="0")
    v_ideal = tk.BooleanVar(value=False)
    v_iang = tk.StringVar(value="0.5")
    v_idist = tk.StringVar(value="0.05")
    v_ai = tk.BooleanVar(value=False)

    def pick_in():
        p = filedialog.askopenfilename(title="STL ya da 3MF dosyasi sec",
                                       filetypes=[("STL, 3MF", "*.stl *.3mf"), ("Tum dosyalar", "*.*")])
        if p:
            v_in.set(p)
            v_out.set(_default_out(p))

    def pick_out():
        p = filedialog.asksaveasfilename(title="STEP dosyasi", defaultextension=".step",
                                         filetypes=[("STEP", "*.step *.stp")])
        if p:
            v_out.set(p)

    r = 0
    ttk.Label(frm, text="STL / 3MF dosyasi:").grid(row=r, column=0, sticky="w")
    ttk.Entry(frm, textvariable=v_in, width=70).grid(row=r, column=1, sticky="we", padx=4)
    ttk.Button(frm, text="Sec...", command=pick_in).grid(row=r, column=2)
    r += 1
    ttk.Label(frm, text="STEP ciktisi:").grid(row=r, column=0, sticky="w")
    ttk.Entry(frm, textvariable=v_out, width=70).grid(row=r, column=1, sticky="we", padx=4)
    ttk.Button(frm, text="Sec...", command=pick_out).grid(row=r, column=2)
    r += 1
    box = ttk.LabelFrame(frm, text="Ayarlar", padding=8)
    box.grid(row=r, column=0, columnspan=3, sticky="we", pady=8)
    ttk.Label(box, text="Tolerans (mm):").grid(row=0, column=0, sticky="w")
    ttk.Entry(box, textvariable=v_tol, width=10).grid(row=0, column=1, sticky="w", padx=4)
    ttk.Label(box, text="STL koselerinin yuzeye izin verilen en buyuk uzakligi. Buyudukce daha cok yuzey birlesir.",
              foreground="#555").grid(row=0, column=2, sticky="w")
    ttk.Checkbutton(box, text="Temas eden / ic ice gecen govdeleri birlestir", variable=v_merge).grid(
        row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))
    ttk.Label(box, text="Bosluk toleransi (mm):").grid(row=2, column=0, sticky="w")
    ttk.Entry(box, textvariable=v_gap, width=10).grid(row=2, column=1, sticky="w", padx=4)
    ttk.Label(box, text="Bu mesafeden yakin duran duz yuzler 'temas ediyor' sayilir (0 = sadece gercek temas).",
              foreground="#555").grid(row=2, column=2, sticky="w")
    ttk.Label(box, text="Egri yuzey aci siniri (derece):").grid(row=3, column=0, sticky="w")
    ttk.Entry(box, textvariable=v_angle, width=10).grid(row=3, column=1, sticky="w", padx=4)
    ttk.Label(box, text="Komsu fasetler arasi bu acidan kucukse ayni egri yuzeyin parcasi sayilir.",
              foreground="#555").grid(row=3, column=2, sticky="w")
    ttk.Label(box, text="Sehim siniri (mm):").grid(row=4, column=0, sticky="w")
    ttk.Entry(box, textvariable=v_sag, width=10).grid(row=4, column=1, sticky="w", padx=4)
    ttk.Label(box, text="Yuzey ile duz ucgenler arasi izin verilen en buyuk fark. 0 = otomatik. Fasetli tasarimlari korur.",
              foreground="#555").grid(row=4, column=2, sticky="w")
    r += 1
    box2 = ttk.LabelFrame(frm, text="Idealestirme (v2)", padding=8)
    box2.grid(row=r, column=0, columnspan=3, sticky="we", pady=(0, 8))
    ttk.Checkbutton(box2, text="Idealestir: neredeyse paralel, esmerkezli, esit yaricapli, esduzlem yuzeyleri tam hale getir",
                    variable=v_ideal).grid(row=0, column=0, columnspan=5, sticky="w")
    ttk.Label(box2, text="Aci siniri (derece):").grid(row=1, column=0, sticky="w")
    ttk.Entry(box2, textvariable=v_iang, width=8).grid(row=1, column=1, sticky="w", padx=4)
    ttk.Label(box2, text="En buyuk kayma (mm):").grid(row=1, column=2, sticky="w", padx=(12, 0))
    ttk.Entry(box2, textvariable=v_idist, width=8).grid(row=1, column=3, sticky="w", padx=4)
    ttk.Label(box2, text="Hicbir yuz bundan fazla kaymaz; her degisiklik raporlanir.", foreground="#555").grid(row=1, column=4, sticky="w")
    ttk.Checkbutton(box2, text="Kararsiz noktalari AI'a sor (istege bagli)", variable=v_ai).grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))
    ttk.Button(box2, text="AI ayarlari...", command=lambda: ai_settings(root)).grid(row=2, column=3, columnspan=2, sticky="w", pady=(4, 0))
    r += 1
    btn = ttk.Button(frm, text="Donustur")
    btn.grid(row=r, column=0, sticky="w")
    status = ttk.Label(frm, text="")
    status.grid(row=r, column=1, columnspan=2, sticky="w", padx=8)
    r += 1
    logbox = ttk.Frame(frm)
    logbox.grid(row=r, column=0, columnspan=3, sticky="nsew", pady=(8, 0))
    txt = tk.Text(logbox, height=20, wrap="word")
    bar = ttk.Scrollbar(logbox, orient="vertical", command=txt.yview)
    txt.configure(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    txt.pack(side="left", fill="both", expand=True)
    frm.rowconfigure(r, weight=1)
    frm.columnconfigure(1, weight=1)

    def log(msg):
        def put():
            follow = txt.yview()[1] >= 0.999        # keep the place if the user scrolled back to read
            txt.insert("end", str(msg) + "\n")
            if follow:
                txt.see("end")
        root.after(0, put)

    def work(path, out, opt):
        try:
            from .convert import convert
            rep = convert(path, out, opt, log=log)
            msg = "Bitti: %d ucgen -> %d yuz, en buyuk sapma %.5f mm" % (rep["tris"], rep["faces"], rep["max_dev"])
            if not rep["valid"]:
                msg += "  (GECERLILIK UYARISI)"
        except Exception as e:
            log(traceback.format_exc())
            msg = "HATA: %s" % e
        root.after(0, lambda: (status.config(text=msg), btn.config(state="normal")))

    def start():
        path = v_in.get().strip().strip('"')
        if not os.path.isfile(path):
            messagebox.showerror("STL -> STEP", "Girdi dosyasi bulunamadi.")
            return
        try:
            from .convert import Options
            opt = Options(tol=float(v_tol.get().replace(",", ".")), merge=v_merge.get(),
                          gap=float(v_gap.get().replace(",", ".")), smooth_deg=float(v_angle.get().replace(",", ".")),
                          sag=float(v_sag.get().replace(",", ".")) or None)
            opt.ideal, opt.ai = v_ideal.get(), v_ai.get()
            opt.ideal_angle = float(v_iang.get().replace(",", "."))
            opt.ideal_dist = float(v_idist.get().replace(",", "."))
        except ValueError:
            messagebox.showerror("STL -> STEP", "Sayisal ayarlardan biri gecersiz.")
            return
        out = v_out.get().strip().strip('"') or _default_out(path)
        btn.config(state="disabled")
        status.config(text="Calisiyor...")
        txt.delete("1.0", "end")
        threading.Thread(target=work, args=(path, out, opt), daemon=True).start()

    btn.config(command=start)
    if os.environ.get("STL2STEP_GUI_TEST"):      # smoke test: build the window and the settings dialog, then close
        root.after(200, lambda: ai_settings(root))
        root.after(1200, root.destroy)
    root.mainloop()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # a console whose code page lacks a character (e.g. a Turkish letter in a file name) must not crash us
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="stl2step", description="STL ya da 3MF dosyasini sadelestirilmis yuzeylerle STEP'e cevirir.")
    ap.add_argument("input", nargs="?", help="STL ya da 3MF dosyasi (verilmezse pencere acilir)")
    ap.add_argument("-o", "--output", help="STEP dosyasi (varsayilan: girdi ile ayni ad)")
    ap.add_argument("--tol", type=float, default=0.01, help="tolerans, mm (varsayilan 0.01)")
    ap.add_argument("--no-merge", action="store_true", help="govdeleri birlestirme")
    ap.add_argument("--gap", type=float, default=0.0, help="birlestirmede bosluk toleransi, mm (varsayilan 0)")
    ap.add_argument("--angle", type=float, default=32.0, help="egri yuzey faset aci siniri, derece (varsayilan 32)")
    ap.add_argument("--sag", type=float, default=0.0, help="sehim siniri, mm: yuzey ile duz ucgenler arasi en buyuk fark (0 = otomatik, parca boyutunun %%0.2'si)")
    ap.add_argument("--ideal", action="store_true", help="idealestir: neredeyse paralel/esmerkezli/esit/esduzlem yuzeyleri tam hale getir")
    ap.add_argument("--ideal-angle", type=float, default=0.5, help="idealestirme aci siniri, derece (varsayilan 0.5)")
    ap.add_argument("--ideal-dist", type=float, default=0.05, help="idealestirmede bir yuzun kayabilecegi en buyuk mesafe, mm (varsayilan 0.05)")
    ap.add_argument("--no-round", action="store_true", help="yaricaplari yuvarlak degerlere cekme")
    ap.add_argument("--ai", action="store_true", help="kararsiz idealestirme noktalarini ayarli AI servisine sor")
    ap.add_argument("--max-seconds", type=float, default=600.0, help="govde basina egri yuzey arama sure siniri, sn (varsayilan 600)")
    ap.add_argument("--gui", action="store_true", help="pencereyi ac (dosya verilirse onceden doldurulur)")
    args = ap.parse_args(argv)
    if args.gui or not args.input:
        run_gui(args.input)
        return 0
    return run_cli(args)


if __name__ == "__main__":
    sys.exit(main())
