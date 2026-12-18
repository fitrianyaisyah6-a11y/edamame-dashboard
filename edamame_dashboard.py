import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from xgboost import XGBClassifier, plot_importance

# =========================================================
# 1. KONFIGURASI HALAMAN & STYLE
# =========================================================
st.set_page_config(
    page_title="Dashboard Klasifikasi EDAmame | DT, RF, XGBoost",
    layout="wide",
)

plt.style.use("seaborn-v0_8-whitegrid")
LABELS_ORDER = ["Kurang Nyaman", "Nyaman", "Sangat Nyaman"]
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = BASE_DIR / "Kuisioner EDAmame_Clean.csv"


def map_comfort_3_classes(val):
  if val <= 2:
    return "Kurang Nyaman"
  elif val == 3:
    return "Nyaman"
  else:
    return "Sangat Nyaman"


def _collect_xgb_nodes(node, depth=0, pos_x=0.0, nodes=None, edges=None):
  if nodes is None:
    nodes = []
  if edges is None:
    edges = []

  node_id = node["nodeid"]
  is_leaf = "leaf" in node

  if is_leaf:
    label = f"leaf={node['leaf']:.6f}"
  else:
    split_cond = node.get("split_condition", "")
    missing_id = node.get("missing")
    missing_txt = f" | missing->{missing_id}" if missing_id is not None else ""
    label = f"{node['split']} < {split_cond}{missing_txt}"

  nodes.append({
      "id": node_id,
      "depth": depth,
      "x": pos_x,
      "label": label,
      "is_leaf": is_leaf,
  })

  children = node.get("children", [])
  if not children:
    return nodes, edges

  yes_id = node.get("yes")
  no_id = node.get("no")
  spread = max(1.6, 4.5 / (2**depth))

  if len(children) == 1:
    child = children[0]
    edge_lbl = "yes" if child["nodeid"] == yes_id else "no"
    child_x = pos_x + (spread * 0.5 if edge_lbl == "yes" else -spread * 0.5)
    edges.append((node_id, child["nodeid"], edge_lbl))
    _collect_xgb_nodes(child, depth + 1, child_x, nodes, edges)
  else:
    left_child, right_child = children[0], children[1]
    left_lbl = "yes" if left_child["nodeid"] == yes_id else "no"
    right_lbl = "no" if right_child["nodeid"] == no_id else "yes"
    edges.append((node_id, left_child["nodeid"], left_lbl))
    edges.append((node_id, right_child["nodeid"], right_lbl))
    _collect_xgb_nodes(left_child, depth + 1, pos_x - spread * 0.5, nodes, edges)
    _collect_xgb_nodes(
        right_child, depth + 1, pos_x + spread * 0.5, nodes, edges
    )

  return nodes, edges


def draw_xgb_tree_matplotlib(xgb_model, tree_idx=0, title=""):
  booster = xgb_model.get_booster()
  dump_json = booster.get_dump(dump_format="json")
  total_trees = len(dump_json)
  safe_idx = max(0, min(tree_idx, total_trees - 1))
  tree_dict = json.loads(dump_json[safe_idx])

  nodes, edges = _collect_xgb_nodes(tree_dict)
  node_map = {n["id"]: n for n in nodes}

  max_depth = max((n["depth"] for n in nodes), default=0)
  min_x = min((n["x"] for n in nodes), default=-1.0)
  max_x = max((n["x"] for n in nodes), default=1.0)

  fig_w = max(12.0, min(28.0, (max_x - min_x + 4.0) * 1.7))
  fig_h = max(5.5, (max_depth + 1) * 2.4)
  fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)

  # Gambar garis cabang
  for src_id, dst_id, edge_lbl in edges:
    src = node_map[src_id]
    dst = node_map[dst_id]
    y_src = -src["depth"] * 2.2
    y_dst = -dst["depth"] * 2.2
    color = "#c0392b" if edge_lbl == "yes" else "#2471a3"

    ax.annotate(
        "",
        xy=(dst["x"], y_dst + 0.42),
        xytext=(src["x"], y_src - 0.42),
        arrowprops=dict(arrowstyle="->", color=color, lw=1.8),
    )
    mid_x = (src["x"] + dst["x"]) / 2
    mid_y = (y_src + y_dst) / 2
    ax.text(
        mid_x,
        mid_y,
        edge_lbl,
        fontsize=10,
        fontweight="bold",
        color=color,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
    )

  # Gambar kotak node
  for n in nodes:
    y_pos = -n["depth"] * 2.2
    box_w = max(2.2, min(4.2, len(n["label"]) * 0.11 + 0.8))
    box_h = 0.82
    face = "#fef5e7" if n["is_leaf"] else "#ebf5fb"
    edge = "#d68910" if n["is_leaf"] else "#2e86c1"

    patch = FancyBboxPatch(
        (n["x"] - box_w / 2, y_pos - box_h / 2),
        box_w,
        box_h,
        boxstyle="round,pad=0.08,rounding_size=0.18",
        facecolor=face,
        edgecolor=edge,
        linewidth=1.5,
    )
    ax.add_patch(patch)
    ax.text(
        n["x"],
        y_pos,
        n["label"],
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold" if not n["is_leaf"] else "normal",
        color="#1c2833",
    )

  ax.set_xlim(min_x - 2.6, max_x + 2.6)
  ax.set_ylim(-(max_depth + 0.9) * 2.2, 1.1)
  ax.axis("off")
  if title:
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
  plt.tight_layout()
  return fig, total_trees


# =========================================================
# 2. FUNGSI TRAINING 3 MODEL KLASIFIKASI (CACHE)
# =========================================================
@st.cache_resource
def train_classification_models(csv_path=str(DEFAULT_CSV_PATH)):
  df_mapped = pd.read_csv(csv_path)

  column_mapping = {
      df_mapped.columns[0]: "Timestamp",
      df_mapped.columns[1]: "Apakah anda bersedia mengisi kuisioner ini?",
      df_mapped.columns[2]: "Nama Lengkap",
      df_mapped.columns[3]: "NPM /NIM /NIP",
      df_mapped.columns[4]: "fakultas",
      df_mapped.columns[6]: "Nomer Whatsapp",
      df_mapped.columns[7]: "frekuensi_minggu",
      df_mapped.columns[8]: "tingkat_kenyamanan",
      df_mapped.columns[9]: "durasi_jam",
      df_mapped.columns[10]: "pengeluaran_rp",
      df_mapped.columns[11]: "repeat_visit",
      df_mapped.columns[12]: "variasi_kafe",
      df_mapped.columns[13]: "area_nugas",
      df_mapped.columns[14]: "waktu_favorit",
      df_mapped.columns[15]: "jumlah_perangkat",
      df_mapped.columns[16]: "produktivitas",
      df_mapped.columns[17]: "persen_tugas_selesai",
      df_mapped.columns[18]: "gangguan_kebisingan",
      df_mapped.columns[19]: "kendala_wifi_stopkontak",
      df_mapped.columns[20]: "jumlah_teman",
      df_mapped.columns[21]: "jumlah_pesanan",
  }
  df_mapped = df_mapped.rename(columns=column_mapping)

  y = df_mapped["tingkat_kenyamanan"]

  fitur_ekslusi = [
      "Timestamp",
      "Apakah anda bersedia mengisi kuisioner ini?",
      "Nama Lengkap",
      "NPM /NIM /NIP",
      "Nomer Whatsapp",
      "tingkat_kenyamanan",
  ]
  fitur_kolom = [col for col in df_mapped.columns if col not in fitur_ekslusi]

  X_mapped = df_mapped[fitur_kolom]
  X_encoded = pd.get_dummies(X_mapped, drop_first=True)

  le = LabelEncoder()
  y_encoded = le.fit_transform(y)

  X_train, X_test, y_train, y_test = train_test_split(
      X_encoded,
      y_encoded,
      test_size=0.2,
      random_state=42,
      stratify=y_encoded,
  )

  y_train_mapped = np.array([map_comfort_3_classes(val) for val in y_train])
  y_test_mapped = np.array([map_comfort_3_classes(val) for val in y_test])

  dt_clf = DecisionTreeClassifier(random_state=42)
  dt_clf.fit(X_train, y_train_mapped)
  pred_dt = dt_clf.predict(X_test)

  rf_clf = RandomForestClassifier(random_state=42)
  rf_clf.fit(X_train, y_train_mapped)
  pred_rf = rf_clf.predict(X_test)

  xgb_clf = XGBClassifier(
      n_estimators=100,
      max_depth=4,
      learning_rate=0.1,
      subsample=0.8,
      colsample_bytree=0.8,
      objective="multi:softprob",
      num_class=len(le.classes_),
      eval_metric="mlogloss",
      random_state=42,
  )
  xgb_clf.fit(X_train, y_train)
  pred_xgb_raw = xgb_clf.predict(X_test)
  pred_xgb = np.array([map_comfort_3_classes(val) for val in pred_xgb_raw])

  return {
      "X_encoded": X_encoded,
      "le": le,
      "y_test_3": y_test_mapped,
      "dt": {"model": dt_clf, "pred": pred_dt},
      "rf": {"model": rf_clf, "pred": pred_rf},
      "xgb": {"model": xgb_clf, "pred": pred_xgb},
  }


# =========================================================
# 3. HEADER & EVALUASI 3 METODE KLASIFIKASI
# =========================================================
st.title("Klasifikasi Tingkat Kenyamanan Ruang Kerja Kedai Kopi")
st.caption(
    "Perbandingan Decision Tree, Random Forest, dan XGBoost (Kelompok EDAmame)"
)

try:
  bundle = train_classification_models(str(DEFAULT_CSV_PATH))
except FileNotFoundError:
  st.error(
      "File `Kuisioner EDAmame_Clean.csv` tidak ditemukan. Pastikan file berada"
      " satu folder dengan aplikasi Streamlit ini."
  )
  st.stop()

y_test_3 = bundle["y_test_3"]
X_encoded = bundle["X_encoded"]
le = bundle["le"]

st.subheader("Ringkasan Performa 3 Metode")
summary_rows = []
model_meta = [
    ("Decision Tree", "dt", "Blues"),
    ("Random Forest", "rf", "Greens"),
    ("XGBoost", "xgb", "YlOrBr"),
]

for label_name, key, _ in model_meta:
  y_pred = bundle[key]["pred"]
  summary_rows.append({
      "Model": label_name,
      "Akurasi": round(accuracy_score(y_test_3, y_pred), 4),
      "Macro F1-Score": round(
          f1_score(y_test_3, y_pred, average="macro", zero_division=0), 4
      ),
  })

st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

st.divider()

pilih_model_label = st.selectbox(
    "Pilih Detail Model untuk Ditampilkan",
    ["Decision Tree", "Random Forest", "XGBoost"],
)
key_map = {"Decision Tree": "dt", "Random Forest": "rf", "XGBoost": "xgb"}
cmap_map = {
    "Decision Tree": "Blues",
    "Random Forest": "Greens",
    "XGBoost": "YlOrBr",
}

active_key = key_map[pilih_model_label]
active_pred = bundle[active_key]["pred"]
active_model = bundle[active_key]["model"]

m_col1, m_col2 = st.columns(2)
m_col1.metric(
    "Akurasi Model", f"{accuracy_score(y_test_3, active_pred) * 100:.2f}%"
)
m_col2.metric(
    "Macro F1-Score",
    f"{f1_score(y_test_3, active_pred, average='macro', zero_division=0):.4f}",
)

vis_col1, vis_col2 = st.columns(2)
with vis_col1:
  cm = confusion_matrix(y_test_3, active_pred, labels=LABELS_ORDER)
  fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.5))
  sns.heatmap(
      cm,
      annot=True,
      fmt="d",
      cmap=cmap_map[pilih_model_label],
      xticklabels=LABELS_ORDER,
      yticklabels=LABELS_ORDER,
      ax=ax_cm,
  )
  ax_cm.set_title(f"{pilih_model_label} Confusion Matrix")
  ax_cm.set_xlabel("Predicted Label")
  ax_cm.set_ylabel("True Label")
  plt.tight_layout()
  st.pyplot(fig_cm)
  plt.close(fig_cm)

with vis_col2:
  st.write("**Classification Report**")
  rep_dict = classification_report(
      y_test_3,
      active_pred,
      labels=LABELS_ORDER,
      output_dict=True,
      zero_division=0,
  )
  st.dataframe(
      pd.DataFrame(rep_dict).transpose().round(3), use_container_width=True
  )

if pilih_model_label == "XGBoost":
  st.markdown("### Top 10 Feature Importance (XGBoost)")
  fig_imp, ax_imp = plt.subplots(figsize=(8, 4.5))
  plot_importance(active_model, max_num_features=10, ax=ax_imp)
  ax_imp.set_title("Top 10 Feature Importance - XGBoost", fontweight="bold")
  plt.tight_layout()
  st.pyplot(fig_imp)
  plt.close(fig_imp)

  st.markdown("### Struktur Pohon XGBoost (Tanpa Graphviz)")
  booster = active_model.get_booster()
  total_trees = len(booster.get_dump())
  num_classes = len(le.classes_)

  tree_idx = st.slider(
      "Pilih Indeks Pohon XGBoost (num_trees)",
      min_value=0,
      max_value=max(total_trees - 1, 0),
      value=0,
      step=1,
      key="xgb_tree_idx",
  )

  boosting_iter = (tree_idx // num_classes) + 1
  class_code = tree_idx % num_classes
  class_label = (
      f"Kelas {le.classes_[class_code]} -> "
      f"{map_comfort_3_classes(le.classes_[class_code])}"
  )

  fig_xgb_tree, total_trees = draw_xgb_tree_matplotlib(
      active_model,
      tree_idx=tree_idx,
      title=(
          f"Struktur Pohon XGBoost | num_trees={tree_idx} "
          f"(Iterasi #{boosting_iter}, {class_label})"
      ),
  )
  st.pyplot(fig_xgb_tree, use_container_width=True)
  plt.close(fig_xgb_tree)

  st.caption(
      f"Total pohon dalam ensemble: {total_trees} ({num_classes} pohon per"
      " iterasi untuk objective multi:softprob). Nilai leaf adalah bobot"
      " margin/log-odds, bukan label kelas langsung."
  )

if pilih_model_label == "Random Forest":
  st.markdown(
      "### Visualisasi Salah Satu Pohon di Random Forest (Estimator ke-100,"
      " Max Depth 2)"
  )
  n_est = len(active_model.estimators_)
  est_idx = 99 if n_est > 99 else n_est - 1
  fig_tree, ax_tree = plt.subplots(figsize=(26, 12), dpi=200)
  plot_tree(
      active_model.estimators_[est_idx],
      max_depth=2,
      feature_names=list(X_encoded.columns),
      class_names=[f"Kenyamanan {x}" for x in le.classes_],
      filled=True,
      rounded=True,
      fontsize=11,
      ax=ax_tree,
  )
  ax_tree.set_title(
      f"Random Forest Estimator #{est_idx + 1} (Max Depth = 2)",
      fontsize=14,
      fontweight="bold",
  )
  plt.tight_layout()
  st.pyplot(fig_tree, use_container_width=True)
  plt.close(fig_tree)