
import streamlit as st
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from PIL import Image
import io
import plotly.express as px

# -------- CONFIG --------
DATA_PATH = "clean_molecule_data.csv"
st.set_page_config(page_title="SMILES Molecules Dashboard", layout="wide")

# -------- UTILITIES --------
@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    # Optional: Sample 5,000 rows if dataset is huge for faster dashboard rendering
    if len(df) > 5000:
        df = df.sample(5000, random_state=42).reset_index(drop=True)
    return df

def mol_from_smiles(smiles):
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None

@st.cache_data
def compute_descriptors(df_input, smiles_col="SMILES"):
    df = df_input.copy()
    cols_to_add = [
        "MolWt", "LogP", "NumHDonors", "NumHAcceptors",
        "TPSA", "NumRotatableBonds", "NumAromaticRings",
        "LipinskiViolations", "ValidSMILES"
    ]
    for c in cols_to_add:
        if c not in df.columns:
            df[c] = np.nan

    for i, smi in enumerate(df[smiles_col].astype(str)):
        mol = mol_from_smiles(smi)
        if mol is None:
            df.at[i, "ValidSMILES"] = False
            continue
        df.at[i, "ValidSMILES"] = True
        df.at[i, "MolWt"] = Descriptors.MolWt(mol)
        df.at[i, "LogP"] = Crippen.MolLogP(mol)
        df.at[i, "NumHDonors"] = Lipinski.NumHDonors(mol)
        df.at[i, "NumHAcceptors"] = Lipinski.NumHAcceptors(mol)
        df.at[i, "TPSA"] = rdMolDescriptors.CalcTPSA(mol)
        df.at[i, "NumRotatableBonds"] = Lipinski.NumRotatableBonds(mol)
        df.at[i, "NumAromaticRings"] = rdMolDescriptors.CalcNumAromaticRings(mol)

        violations = 0
        if df.at[i, "MolWt"] > 500: violations += 1
        if df.at[i, "LogP"] > 5: violations += 1
        if df.at[i, "NumHDonors"] > 5: violations += 1
        if df.at[i, "NumHAcceptors"] > 10: violations += 1
        df.at[i, "LipinskiViolations"] = violations

    df["LipinskiDruglike"] = df["LipinskiViolations"] == 0
    return df

def draw_molecule_image(smiles, size=(400, 300)):
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    png = drawer.GetDrawingText()
    return Image.open(io.BytesIO(png))

# -------- APPLICATION --------
st.title("💊 SMILES Molecules — Interactive Dashboard")
st.markdown("Compute RDKit molecular descriptors, apply Lipinski filter, and visualize results.")

with st.spinner("Loading dataset..."):
    df_raw = load_data(DATA_PATH)

possible_smiles_cols = [c for c in df_raw.columns if "smile" in c.lower()]
SMILES_COL = possible_smiles_cols[0] if possible_smiles_cols else df_raw.columns[0]

with st.spinner("Computing RDKit descriptors..."):
    df = compute_descriptors(df_raw, smiles_col=SMILES_COL)

df_valid = df[df["ValidSMILES"] == True].copy()

# --- Sidebar filters ---
st.sidebar.header("Filters")
min_mw, max_mw = float(df_valid["MolWt"].min()), float(df_valid["MolWt"].max())
mw_range = st.sidebar.slider("Molecular Weight", min_mw, max_mw, (min_mw, max_mw))

logp_min, logp_max = float(df_valid["LogP"].min()), float(df_valid["LogP"].max())
logp_range = st.sidebar.slider("LogP Range", logp_min, logp_max, (logp_min, logp_max))

filter_type = st.sidebar.radio("Lipinski filter", ["All", "Drug-like", "Non-drug-like"])

df_filtered = df_valid[
    (df_valid["MolWt"].between(*mw_range)) &
    (df_valid["LogP"].between(*logp_range))
].copy()

if filter_type == "Drug-like":
    df_filtered = df_filtered[df_filtered["LipinskiViolations"] == 0]
elif filter_type == "Non-drug-like":
    df_filtered = df_filtered[df_filtered["LipinskiViolations"] > 0]

# --- Top metrics ---
st.subheader("🔹 Summary")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Valid Molecules", len(df_valid))
col2.metric("Drug-like Count", int(df_valid["LipinskiDruglike"].sum()))
col3.metric("Avg MolWt", f"{df_valid['MolWt'].mean():.2f}")
col4.metric("Avg LogP", f"{df_valid['LogP'].mean():.2f}")

if len(df_filtered) == 0:
    st.warning("No molecules match the current filter settings.")
    st.stop()

# --- Visualization ---
left, right = st.columns((3, 2))

with left:
    st.markdown("### 📦 Descriptor Box Plots")
    desc = ["MolWt", "LogP", "NumHDonors", "NumHAcceptors", "TPSA", "NumRotatableBonds"]
    melted = df_filtered[desc].melt(var_name="Descriptor", value_name="Value")
    st.plotly_chart(px.box(melted, x="Descriptor", y="Value", points="outliers"), use_container_width=True)

    st.markdown("### 🔥 Correlation Heatmap")
    corr = df_filtered[desc].corr()
    st.plotly_chart(px.imshow(corr, text_auto=True, aspect="auto"), use_container_width=True)

    st.markdown("### 📈 LogP vs MolWt Trend")
    df_filtered["MolWt_bin"] = pd.cut(df_filtered["MolWt"], bins=20).astype(str)
    trend = df_filtered.groupby("MolWt_bin", observed=False).mean(numeric_only=True).reset_index()
    fig = px.line(trend, x="MolWt_bin", y="LogP", title="Mean LogP vs MolWt")
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.markdown("### 🧬 Sample Molecules")
    df_filtered = df_filtered.reset_index(drop=True)
    st.dataframe(df_filtered[[SMILES_COL, "MolWt", "LogP", "TPSA", "LipinskiViolations"]].head(20))
    
    idx = st.number_input("Select molecule index:", 0, len(df_filtered) - 1, 0)
    selected_smiles = df_filtered.iloc[int(idx)][SMILES_COL]
    img = draw_molecule_image(selected_smiles, size=(400, 300))
    if img:
        st.image(img, caption=f"SMILES: {selected_smiles}")

    st.download_button(
        "Download Processed CSV",
        df_filtered.to_csv(index=False).encode("utf-8"),
        "processed_molecules.csv",
        mime="text/csv"
    )
