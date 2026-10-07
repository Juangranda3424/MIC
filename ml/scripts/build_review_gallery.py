"""Genera una galería HTML para revisar imágenes candidatas y exportar decisiones.

Lee un CSV de scores (por ejemplo reports/blurry/quality_all.csv), filtra por
los umbrales indicados y produce un HTML autocontenido que se abre con doble
clic en el navegador: grilla de thumbnails, visor con flechas, marcado
mantener/borrar con teclado, persistencia en localStorage y exportación CSV.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "ml/datasets/processed/weapons_yolo"
DEFAULT_CSV = PROJECT_ROOT / "ml/datasets/processed/reports/blurry/quality_all.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "ml/datasets/processed/reports/blurry/review.html"


@dataclass(frozen=True)
class Candidate:
    split: str
    stem: str
    sharpness: float
    brightness: float
    objects: int
    flags: str
    relative_path: str

    @property
    def decision_key(self) -> str:
        return f"{self.split}/{self.stem}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="CSV con los scores")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--max-sharpness",
        type=float,
        default=None,
        help="Incluir solo imágenes con nitidez menor a este valor",
    )
    parser.add_argument(
        "--with-objects-only",
        action="store_true",
        help="Incluir solo imágenes con objetos anotados",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limitar la cantidad de imágenes (para probar)",
    )
    return parser.parse_args()


def relative_image_path(output: Path, dataset: Path, split: str, stem: str) -> str:
    """Ruta de la imagen relativa al HTML, para que funcione con file://."""
    images_root = (dataset / "images").resolve()
    prefix = os.path.relpath(images_root, output.parent.resolve())
    return f"{prefix}/{split}/{stem}.jpg".replace(os.sep, "/")


def load_candidates(args: argparse.Namespace) -> list[Candidate]:
    output = args.output.resolve()
    dataset = args.dataset.resolve()
    candidates: list[Candidate] = []
    with args.csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sharpness = float(row["sharpness"])
            objects = int(row["objects"])
            if args.max_sharpness is not None and sharpness >= args.max_sharpness:
                continue
            if args.with_objects_only and objects <= 0:
                continue
            candidates.append(
                Candidate(
                    split=row["split"],
                    stem=row["stem"],
                    sharpness=sharpness,
                    brightness=float(row["brightness"]),
                    objects=objects,
                    flags=row.get("flags", ""),
                    relative_path=relative_image_path(output, dataset, row["split"], row["stem"]),
                )
            )
    candidates.sort(key=lambda item: item.sharpness)
    if args.limit is not None:
        candidates = candidates[: args.limit]
    return candidates


PAGE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Revisión de imágenes — MIC</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #14161a; color: #e6e8ea;
         font: 14px/1.45 system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  header { position: sticky; top: 0; z-index: 5; background: #1b1e24;
           border-bottom: 1px solid #2c313a; padding: 10px 16px;
           display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }
  header h1 { font-size: 15px; margin: 0 10px 0 0; font-weight: 600; }
  .stat { padding: 3px 9px; border-radius: 999px; background: #262b33;
          font-variant-numeric: tabular-nums; }
  .stat.keep { background: #14432a; color: #7ee2a8; }
  .stat.del  { background: #4a1d1d; color: #ff9a9a; }
  .stat.pend { background: #3a3420; color: #f2d67a; }
  button, select, input { background: #262b33; color: #e6e8ea; border: 1px solid #383f4a;
          border-radius: 6px; padding: 5px 10px; font: inherit; cursor: pointer; }
  button:hover { background: #31373f; }
  input[type=search] { cursor: text; min-width: 170px; }
  #grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
          gap: 10px; padding: 14px; }
  .card { background: #1b1e24; border: 1px solid #2c313a; border-radius: 8px;
          overflow: hidden; cursor: pointer; position: relative; }
  .card img { width: 100%; aspect-ratio: 16/9; object-fit: cover; display: block;
              background: #000; }
  .card .meta { padding: 6px 8px; font-size: 11.5px; color: #aeb4bd;
                font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
                word-break: break-all; }
  .badge { position: absolute; top: 6px; left: 6px; font-size: 11px; padding: 2px 7px;
           border-radius: 999px; font-weight: 600; }
  .badge.keep { background: #1c7a45; color: #fff; }
  .badge.del  { background: #b33131; color: #fff; }
  .card.k { border-color: #2f7a4f; }
  .card.d { border-color: #a33; opacity: .55; }
  #viewer { position: fixed; inset: 0; background: rgba(8,9,11,.96); z-index: 20;
            display: none; flex-direction: column; }
  #viewer.open { display: flex; }
  #stage { flex: 1; display: flex; align-items: center; justify-content: center;
           padding: 12px; min-height: 0; }
  #stage img { max-width: 100%; max-height: 100%; object-fit: contain; }
  #vbar { display: flex; gap: 12px; align-items: center; justify-content: center;
          padding: 10px; background: #1b1e24; border-top: 1px solid #2c313a;
          flex-wrap: wrap; }
  #vmeta { font-family: ui-monospace, Menlo, monospace; font-size: 12.5px; color: #aeb4bd; }
  .key { background: #262b33; border: 1px solid #383f4a; border-radius: 4px;
         padding: 1px 6px; font-size: 11px; }
  #help { position: fixed; inset: auto 0 0 0; background: #1b1e24;
          border-top: 1px solid #2c313a; padding: 10px 16px; font-size: 13px;
          display: none; z-index: 30; }
  #help.open { display: block; }
</style>
</head>
<body>
<header>
  <h1>Revisión de imágenes</h1>
  <span class="stat" id="total">0</span>
  <span class="stat pend" id="st-pend">0 pendientes</span>
  <span class="stat keep" id="st-keep">0 mantener</span>
  <span class="stat del" id="st-del">0 borrar</span>
  <select id="filter" title="Filtrar">
    <option value="all">Todas</option>
    <option value="pend">Pendientes</option>
    <option value="keep">Mantener</option>
    <option value="del">Borrar</option>
  </select>
  <input type="search" id="search" placeholder="Buscar por nombre…">
  <button id="reset" title="Borra todas las marcas">Reiniciar</button>
  <button id="export">Exportar CSV</button>
  <button id="help-btn">Atajos (?)</button>
</header>

<div id="grid"></div>

<div id="viewer">
  <div id="stage"><img id="vimg" alt=""></div>
  <div id="vbar">
    <button id="prev">← Anterior</button>
    <span id="vmeta"></span>
    <button id="next">Siguiente →</button>
    <span class="key">K</span> mantener
    <span class="key">D</span> borrar
    <span class="key">Esc</span> cerrar
  </div>
</div>

<div id="help">
  <b>Atajos:</b>
  <span class="key">←</span> <span class="key">→</span> navegar ·
  <span class="key">K</span> mantener ·
  <span class="key">D</span> borrar ·
  <span class="key">U</span> sin decidir ·
  <span class="key">Enter</span> abrir/cerrar ·
  <span class="key">Esc</span> cerrar ·
  <span class="key">?</span> esta ayuda ·
  Las marcas se guardan solas en este navegador (localStorage).
  Al terminar, <b>Exportar CSV</b> y pasame el archivo.
</div>

<script>
const DATA = __DATA__;
const KEY = "__STORAGE_KEY__";
const decisions = Object.assign({}, JSON.parse(localStorage.getItem(KEY) || "{}"));

const grid = document.getElementById("grid");
const viewer = document.getElementById("viewer");
const vimg = document.getElementById("vimg");
const vmeta = document.getElementById("vmeta");
const filterEl = document.getElementById("filter");
const searchEl = document.getElementById("search");
let current = 0;
let visible = [];

function save() { localStorage.setItem(KEY, JSON.stringify(decisions)); }

function stats() {
  let k = 0, d = 0;
  visible.forEach(i => {
    const v = decisions[DATA[i].key];
    if (v === "keep") k++;
    else if (v === "del") d++;
  });
  document.getElementById("total").textContent = DATA.length + " imágenes";
  document.getElementById("st-pend").textContent = (DATA.length - k - d) + " pendientes";
  document.getElementById("st-keep").textContent = k + " mantener";
  document.getElementById("st-del").textContent = d + " borrar";
}

function matches(i) {
  const item = DATA[i];
  const d = decisions[item.key];
  const f = filterEl.value;
  if (f === "pend" && d) return false;
  if (f === "keep" && d !== "keep") return false;
  if (f === "del" && d !== "del") return false;
  const q = searchEl.value.trim().toLowerCase();
  return !q || item.key.toLowerCase().includes(q);
}

function render() {
  visible = DATA.map((_, i) => i).filter(matches);
  grid.innerHTML = "";
  visible.forEach(i => {
    const item = DATA[i];
    const d = decisions[item.key];
    const card = document.createElement("div");
    card.className = "card" + (d === "keep" ? " k" : d === "del" ? " d" : "");
    card.innerHTML =
      (d ? '<span class="badge ' + (d === "keep" ? 'keep">Mantener' : 'del">Borrar') + '</span>' : '') +
      '<img loading="lazy" src="' + item.src + '" alt="">' +
      '<div class="meta">' + item.key + '<br>nitidez=' + item.sharp +
      ' · brillo=' + item.bri + ' · objs=' + item.objs + '</div>';
    card.onclick = () => open(i);
    grid.appendChild(card);
  });
  stats();
}

function open(i) {
  current = i;
  const item = DATA[visible[i]];
  vimg.src = item.src;
  vmeta.textContent = item.key + "  ·  nitidez=" + item.sharp +
    "  brillo=" + item.bri + "  objs=" + item.objs +
    "  [" + item.flags + "]  ·  " + (i + 1) + "/" + visible.length;
  viewer.classList.add("open");
}

function close() { viewer.classList.remove("open"); }

function step(delta) {
  if (!visible.length) return;
  current = (current + delta + visible.length) % visible.length;
  open(current);
}

function mark(value) {
  if (!visible.length) return;
  const item = DATA[visible[current]];
  if (value === null) delete decisions[item.key];
  else decisions[item.key] = value;
  save();
  render();
  if (viewer.classList.contains("open")) open(current);
}

document.getElementById("prev").onclick = () => step(-1);
document.getElementById("next").onclick = () => step(1);
document.getElementById("help-btn").onclick = () =>
  document.getElementById("help").classList.toggle("open");
document.getElementById("reset").onclick = () => {
  if (confirm("¿Borrar todas las marcas?")) { decisions = {}; save(); render(); }
};
document.getElementById("export").onclick = () => {
  const rows = [["split","stem","sharpness","brightness","objects","flags","decision"]];
  DATA.forEach(item => {
    const parts = item.key.split("/");
    const d = decisions[item.key] || "pendiente";
    rows.push([parts[0], parts[1], item.sharp, item.bri, item.objs, item.flags, d]);
  });
  const csv = rows.map(r => r.map(c => '"' + String(c).replace(/"/g, '""') + '"').join(",")).join("\n");
  const blob = new Blob(["\ufeff" + csv], {type: "text/csv;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "review_decisions.csv";
  a.click();
};
filterEl.onchange = render;
searchEl.oninput = render;

document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  const openState = viewer.classList.contains("open");
  if (e.key === "ArrowLeft")  { e.preventDefault(); step(-1); }
  else if (e.key === "ArrowRight") { e.preventDefault(); step(1); }
  else if (e.key === "Enter") { openState ? close() : open(current); }
  else if (e.key === "Escape") close();
  else if (e.key === "?" || e.key === "/") document.getElementById("help").classList.toggle("open");
  else if (openState && (e.key === "k" || e.key === "K")) mark("keep");
  else if (openState && (e.key === "d" || e.key === "D")) mark("del");
  else if (openState && (e.key === "u" || e.key === "U")) mark(null);
});

render();
</script>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    candidates = load_candidates(args)
    if not candidates:
        raise SystemExit("Ninguna imagen coincide con los filtros indicados")

    payload = [
        {
            "key": item.decision_key,
            "src": item.relative_path,
            "sharp": round(item.sharpness, 1),
            "bri": round(item.brightness, 1),
            "objs": item.objects,
            "flags": item.flags or "-",
        }
        for item in candidates
    ]
    document = PAGE.replace("__DATA__", json.dumps(payload, ensure_ascii=False))
    document = document.replace("__STORAGE_KEY__", f"mic-review-{args.csv.stem}")

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")

    print(f"Galería: {output}")
    print(f"Imágenes: {len(payload)}")
    print(f"Ejemplo de ruta: {html.escape(payload[0]['src'])}")
    print("Abrila con doble clic en el navegador.")


if __name__ == "__main__":
    main()
