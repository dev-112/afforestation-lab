"""Afforestation Lab: a clearer, decision-oriented Streamlit dashboard.

Drop this file into the existing prototype. It uses the unchanged models,
CSV schemas and planning functions. The AI Assistant requires groq and python-dotenv.
"""
import json
from html import escape

import folium
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config import DATA_DIR, MODEL_DIR, ELIGIBLE, SITE_FEATURES, YEARS
from planning import optimize

st.set_page_config(
    page_title="Afforestation Lab",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Layout styling only: keep Streamlit's native colours, widgets and theme.
st.markdown("""
<style>
    .block-container {
        max-width: 1320px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
    [data-testid="stMetric"] {
        border: 1px solid rgba(127, 140, 133, .26);
        border-radius: 14px;
        padding: 15px 17px;
        min-height: 104px;
    }
    [data-testid="stMetricLabel"] p {
        font-size: .86rem;
        font-weight: 500;
    }
    [data-testid="stMetricValue"] { font-size: 1.75rem; }
    [data-testid="stIFrame"] iframe { border-radius: 12px; }
    .forest-header {
        background: linear-gradient(115deg, #153c32, #245943);
        border-radius: 18px;
        padding: 25px 30px;
        margin-bottom: 15px;
        color: #fff;
    }
    .forest-header .eyebrow {
        color: #b5d8c6;
        letter-spacing: .09em;
        font-size: .74rem;
        font-weight: 650;
        text-transform: uppercase;
        margin: 0 0 7px;
    }
    .forest-header h1 {
        font-size: clamp(1.7rem, 3vw, 2.6rem);
        line-height: 1.15;
        padding: 0;
        margin: 0 0 9px;
        color: #fff;
        letter-spacing: -.025em;
    }
    .forest-header p { color: #dfede3; margin: 0; font-size: .98rem; }
    .legend { display: flex; flex-wrap: wrap; gap: 7px 18px;
              margin: 6px 0 14px; font-size: .83rem; }
    .legend span { display: inline-flex; align-items: center; gap: 6px; }
    .legend i { display: inline-block; width: 10px; height: 10px;
                border-radius: 50%; flex-shrink: 0; }
    .site-label {
        font-size: .79rem; font-weight: 600; opacity: .78;
        letter-spacing: .045em; text-transform: uppercase;
        margin: 0 0 4px;
    }
    .stDownloadButton button, .stButton button { border-radius: 8px; }
    @media (max-width: 640px) {
        .forest-header { padding: 20px; }
        [data-testid="stMetricValue"] { font-size: 1.4rem; }
        .block-container { padding-top: 1.25rem; }
    }
</style>
""", unsafe_allow_html=True)


def page_header(title, description):
    st.markdown(f"""
    <div class="forest-header">
        <div class="eyebrow">Compensatory afforestation · Course project</div>
        <h1>{escape(title)}</h1>
        <p>{escape(description)}</p>
    </div>
    """, unsafe_allow_html=True)
    st.caption("Demonstration only: locations, scores, species assumptions and forecasts are synthetic, not real-world ecological recommendations.")


required = [DATA_DIR / f"{name}.csv" for name in ("sites", "species_trials", "recovery")]
required += [MODEL_DIR / f"{name}.joblib" for name in ("suitability", "species", "recovery")]
required.append(MODEL_DIR / "metrics.json")
if not all(path.is_file() for path in required):
    page_header("Afforestation Lab", "Get the demo up and running.")
    st.info("The dashboard needs sample data and trained models. Run these commands in your project folder:")
    st.code("python generate_data.py\npython train_models.py\npython -m streamlit run app.py", language="bash")
    st.stop()


@st.cache_data
def read_sites(version):
    return pd.read_csv(DATA_DIR / "sites.csv")


@st.cache_resource
def load_models(version):
    # These models are generated locally by train_models.py.
    return {name: joblib.load(MODEL_DIR / f"{name}.joblib")
            for name in ("suitability", "species", "recovery")}


@st.cache_data
def score_sites(frame, version):
    out = frame.copy()
    eligible_mask = out["land_type"].eq(ELIGIBLE)
    out["predicted_suitability"] = np.nan
    if eligible_mask.any():
        out.loc[eligible_mask, "predicted_suitability"] = np.clip(
            load_models(version)["suitability"].predict(out.loc[eligible_mask, SITE_FEATURES]),
            0, 100,
        )
    return out


@st.cache_data
def run_planner(site, target, maintenance, min_species, version):
    return optimize(site, load_models(version), target, maintenance, min_species)


data_version = required[0].stat().st_mtime_ns
model_version = tuple(p.stat().st_mtime_ns for p in required[3:])
sites = score_sites(read_sites(data_version), model_version)
if sites.empty:
    st.error("No sample sites found. Run python generate_data.py, then python train_models.py.")
    st.stop()

eligible = sites.loc[sites.land_type.eq(ELIGIBLE)].sort_values(
    "predicted_suitability", ascending=False
)
ranked_sites = sites.sort_values("predicted_suitability", ascending=False, na_position="last")
site_by_id = sites.set_index("site_id").to_dict("index")


def rating(score):
    if pd.isna(score):
        return "Excluded"
    if score >= 75:
        return "High potential"
    if score >= 55:
        return "Moderate potential"
    return "Low potential"


def site_option(site_id):
    obj = site_by_id[site_id]
    score = obj["predicted_suitability"]
    if pd.isna(score):
        return f"{site_id} · Excluded"
    return f"{site_id} · {score:.0f}/100"


# Persistent navigation avoids running the full optimizer while browsing a map.
with st.sidebar:
    st.markdown("## 🌿 Afforestation Lab")
    st.caption("Explore sites and compare plantation plans.")
    page = st.radio(
        "Navigation",
        ["Explore sites", "Plan a plantation", "AI Assistant", "Model results", "Sample data"],
        key="current_page",
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Selected site**")
    site_id = st.selectbox(
        "Choose a demonstration site",
        ranked_sites.site_id.tolist(),
        format_func=site_option,
        key="selected_site",
        help="Sites are sorted by their predicted suitability. Excluded land types appear at the bottom.",
    )
    site = {"site_id": site_id, **site_by_id[site_id]}
    allowed = site["land_type"] == ELIGIBLE
    if allowed:
        st.caption(f"{rating(site['predicted_suitability'])} · simulated degraded former forest")
    else:
        st.caption(f"Excluded · {site['land_type']}")
    st.divider()
    st.caption("All information shown is generated for this academic prototype. No planting decisions should be based on it.")


def navigate(page_name):
    st.session_state.current_page = page_name


def year_label(years):
    return "Not reached" if years is None else ("Already met" if years == 0 else f"{years} years")


def mix_label(result):
    return " · ".join(result["mix"])


def marker_style(score):
    if pd.isna(score):
        return "#89929a", "Excluded"
    if score >= 75:
        return "#23855e", f"{score:.1f}/100 · High potential"
    if score >= 55:
        return "#d49b35", f"{score:.1f}/100 · Moderate potential"
    return "#bd6454", f"{score:.1f}/100 · Low potential"


@st.cache_data
def make_map(frame, selected_id, version):
    center = frame.loc[frame.site_id == selected_id]
    point = center.iloc[0] if not center.empty else frame.iloc[0]
    fmap = folium.Map(
        location=[point.latitude, point.longitude],
        zoom_start=7, tiles="OpenStreetMap", control_scale=True,
    )
    for row in frame.itertuples():
        color, description = marker_style(row.predicted_suitability)
        selected = row.site_id == selected_id
        if selected:
            continue
        folium.CircleMarker(
            [row.latitude, row.longitude],
            radius=4,
            color=color, weight=1, fill=True, fill_color=color, fill_opacity=.80,
            tooltip=f"{escape(str(row.site_id))} · {description}",
            popup=folium.Popup(
                f"<b>{escape(str(row.site_id))}</b><br>{escape(str(row.land_type))}"
                f"<br>{description}<br><small>Synthetic location</small>", max_width=230,
            ),
        ).add_to(fmap)
    if not center.empty:
        row = center.iloc[0]
        color, description = marker_style(row.predicted_suitability)
        folium.CircleMarker(
            [row.latitude, row.longitude], radius=10,
            color="#1f4b78", weight=3, fill=True, fill_color=color,
            fill_opacity=1, tooltip=f"Selected: {escape(str(row.site_id))} · {description}",
            popup=folium.Popup(
                f"<b>{escape(str(row.site_id))} · Selected</b><br>{escape(str(row.land_type))}"
                f"<br>{description}<br><small>Synthetic location</small>", max_width=240,
            ),
        ).add_to(fmap)
    return fmap.get_root().render()


def show_site_conditions(site):
    c1, c2, c3 = st.columns(3)
    c1.metric("Annual rainfall", f"{site['rainfall_mm']:,.0f} mm")
    c2.metric("Average temperature", f"{site['temperature_c']:.1f} °C")
    c3.metric("Existing vegetation", f"{site['initial_cover_pct']:.1f}%")
    with st.expander("View soil and terrain details"):
        a, b, c = st.columns(3)
        a.metric("Soil pH", f"{site['soil_ph']:.2f}")
        b.metric("Soil organic carbon", f"{site['organic_carbon_pct']:.2f}%")
        c.metric("Clay content", f"{site['clay_pct']:.1f}%")
        a, b, c = st.columns(3)
        a.metric("Elevation", f"{site['elevation_m']:,.0f} m")
        b.metric("Slope", f"{site['slope_deg']:.1f}°")
        c.write(f"**Coordinates**\n\n{site['latitude']:.4f}, {site['longitude']:.4f}")
        st.caption("All environmental values are simulated, not measurements at the mapped point.")


def show_explorer():
    page_header("Where should we plant?", "Find demonstration sites that have the right conditions for a plantation.")
    a, b, c = st.columns(3)
    a.metric("Sites evaluated", f"{len(sites):,}")
    b.metric("Eligible sites", f"{len(eligible):,}", help="Only mock degraded former forest is eligible.")
    c.metric("High-potential sites", f"{int((eligible.predicted_suitability >= 75).sum()):,}",
             help="The prototype uses a score of 75 or above as an illustrative high-potential cutoff.")

    st.subheader("Explore candidate locations")
    map_column, detail_column = st.columns([3, 2], gap="large")
    with map_column:
        hide_excluded = st.checkbox("Hide excluded sites", value=False, help="Filters only the map.")
        frame = sites if not hide_excluded else sites.loc[sites.land_type.eq(ELIGIBLE) | sites.site_id.eq(site_id)]
        components.html(make_map(frame, site_id, model_version), height=420, scrolling=False)
        st.markdown("""
        <div class="legend">
            <span><i style="background:#23855e"></i> High (75–100)</span>
            <span><i style="background:#d49b35"></i> Moderate (55–74.9)</span>
            <span><i style="background:#bd6454"></i> Low (below 55)</span>
            <span><i style="background:#89929a"></i> Excluded</span>
            <span><i style="background:#1f4b78"></i> Selected outline</span>
        </div>
        """, unsafe_allow_html=True)
        st.caption("Hover or click a marker for its ID and score. Select that ID in the sidebar to view its details. Map tiles require internet access.")
    with detail_column:
        st.markdown(f"### {site_id}")
        st.caption("Selected demonstration site")
        st.write(f"**Land type:** {site['land_type']}")
        if allowed:
            score = site["predicted_suitability"]
            st.metric("Planting suitability", f"{score:.0f} / 100")
            st.progress(float(score / 100))
            st.markdown(f"**{rating(score)}**")
            st.caption("A modelled suitability score, not a percentage chance of success.")
            st.button("Plan a plantation for this site", type="primary", use_container_width=True,
                      on_click=navigate, args=("Plan a plantation",))
        else:
            st.warning("This site is excluded from afforestation planning in the prototype.")
            st.write("The demonstration protects existing forest, native grassland, wetlands, cropland, built-up and unknown land rather than treating them as available land.")
        st.write(f"**Existing vegetation:** {site['initial_cover_pct']:.1f}%")
        st.write(f"**Rainfall:** {site['rainfall_mm']:,.0f} mm/year")

    st.divider()
    st.subheader("Environmental conditions")
    show_site_conditions(site)

    st.subheader("Highest-scoring sites")
    top = eligible.head(15)[["site_id", "predicted_suitability", "rainfall_mm", "initial_cover_pct"]].copy()
    top = top.rename(columns={
        "site_id": "Site",
        "predicted_suitability": "Suitability / 100",
        "rainfall_mm": "Rainfall (mm/year)",
        "initial_cover_pct": "Vegetation cover (%)",
    })
    st.dataframe(top.round(1), hide_index=True, use_container_width=True,
                 column_config={"Suitability / 100": st.column_config.ProgressColumn(
                     "Suitability / 100", min_value=0, max_value=100, format="%.1f")})
    st.caption("Choose a site ID in the sidebar to compare it with another site.")


def show_plan():
    page_header("How should we plant?", "Compare a single-species baseline with mixed-species plantation strategies.")
    st.subheader(f"Plantation plan for {site_id}")
    if not allowed:
        st.warning(f"This site is classified as {site['land_type']} and is excluded in the prototype.")
        st.button("Choose another site", on_click=navigate, args=("Explore sites",), type="primary")
        return

    st.caption(f"Site suitability: {site['predicted_suitability']:.0f}/100 · Existing vegetation: {site['initial_cover_pct']:.1f}%")
    c1, c2, c3 = st.columns(3)
    target = c1.slider("Target vegetation cover (%)", 40, 95, 70, step=5,
                       help="The same target is used for every tested strategy.")
    maintenance = c2.selectbox("Maintenance level", ["Basic", "Enhanced"],
                               help="Both the comparison baseline and all candidate mixes share this simulated assumption.")
    min_species = c3.selectbox("Minimum tree species", [2, 3, 4],
                               help="The planner compares equal-proportion mixes using up to four species.")
    st.caption("These settings affect simulated recovery only. Tree density and species profiles are fictional assumptions.")
    with st.spinner("Comparing species mixtures and planting densities..."):
        base, best, candidates, ranking = run_planner(site, target, maintenance, min_species, model_version)

    st.divider()
    st.subheader("Recovery outlook")
    base_year, best_year = base["years_to_target"], best["years_to_target"]
    a, b, c = st.columns(3)
    a.metric("Baseline reaches target", year_label(base_year))
    b.metric("Best mix reaches target", year_label(best_year))
    if base_year is not None and best_year is not None:
        difference = base_year - best_year
        c.metric("Mix vs baseline", (f"{difference} yr sooner" if difference > 0 else f"{-difference} yr later" if difference < 0 else "Same time"),
                 help="Difference in whole years to the same vegetation target.")
        if difference > 0:
            st.success(f"The best tested mix reaches {target}% cover {difference} years sooner than the single-species baseline in this simulation.")
        elif difference < 0:
            st.warning(f"The baseline reaches {target}% cover {-difference} years sooner than the best tested mixed-species candidate.")
        else:
            st.info("Both strategies are predicted to reach the target in the same year.")
    elif best_year is not None:
        c.metric("Mix vs baseline", "—", help="A time difference cannot be computed if either strategy misses the target within 30 years.")
        st.success(f"The best tested mix reaches {target}% cover within {best_year} years; the baseline does not reach it within 30 years.")
    elif base_year is not None:
        c.metric("Mix vs baseline", "—", help="A time difference cannot be computed if either strategy misses the target within 30 years.")
        st.warning("The baseline reaches the target within 30 years, but none of the tested mixed-species plans do.")
    else:
        c.metric("Mix vs baseline", "—", help="A time difference cannot be computed if either strategy misses the target within 30 years.")
        st.info("Neither strategy reaches this target in the 30-year forecast. Try a different target or maintenance scenario.")

    st.markdown("#### Vegetation cover over the next 30 years")
    chart = pd.DataFrame({
        "Years after planting": YEARS,
        "Single-species baseline": base["curve"],
        "Highest-ranked mixture": best["curve"],
        "Cover target": [target] * len(YEARS),
    }).set_index("Years after planting")
    st.line_chart(chart, height=340)
    st.caption("Vertical axis: predicted vegetation cover (%). This simplified model assumes cover does not decrease over time. Cover alone is not ecological recovery.")

    st.subheader("Compare planting plans")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Single-species baseline")
        st.caption("Comparison scenario")
        st.markdown(f"**{escape(mix_label(base))}**")
        st.write(f"Planting density: **{base['density']:,} stems/ha**")
        st.write(f"Estimated cover at year 30: **{base['cover_at_30']:.1f}%**")
        st.write(f"Maintenance: {maintenance}")
    with right:
        st.markdown("#### Highest-ranked mixed-species plan")
        st.caption("Best tested candidate for the selected objective")
        st.markdown(f"**{escape(mix_label(best))}**")
        st.write(f"Planting density: **{best['density']:,} stems/ha**")
        st.write(f"Estimated cover at year 30: **{best['cover_at_30']:.1f}%**")
        st.write(f"Maintenance: {maintenance}")
    st.caption("The optimizer ranks plans by earliest target attainment, then highest predicted year-30 cover, then lower planting density. This is not a guarantee of an ecological optimum.")

    st.subheader("Which species are suited to this simulated site?")
    st.caption("Ranked by estimated survival three years after planting, under fictional species profiles.")
    species_table = ranking[["species", "survival_3yr_pct"]].copy().rename(
        columns={"species": "Tree species", "survival_3yr_pct": "Predicted 3-year survival (%)"}
    )
    st.dataframe(species_table.round(1), hide_index=True, use_container_width=True,
                 column_config={"Predicted 3-year survival (%)": st.column_config.ProgressColumn(
                     "Predicted 3-year survival (%)", min_value=0, max_value=100, format="%.1f%%")})
    st.caption("Native status, local suitability and survival rates must be verified with actual botanical and field data.")

    with st.expander(f"See the top 20 of {len(candidates):,} tested candidates"):
        table = pd.DataFrame([{
            "Plantation mix": mix_label(result),
            "Density (stems/ha)": result["density"],
            "Time to target": year_label(result["years_to_target"]),
            "Cover after 30 years (%)": round(result["cover_at_30"], 1),
        } for result in candidates[:20]])
        st.dataframe(table, hide_index=True, use_container_width=True)

    export = pd.DataFrame([{
        "site_id": site_id, "synthetic": True,
        "strategy": label, "species_mix": "|".join(result["mix"]),
        "density_per_ha": result["density"], "maintenance": maintenance,
        "target_cover_pct": target, "years_to_target": result["years_to_target"],
        "cover_at_year_30_pct": round(result["cover_at_30"], 2),
    } for label, result in [("Baseline", base), ("Highest-ranked candidate", best)]])
    st.download_button("Download plantation comparison (CSV)", export.to_csv(index=False),
                       file_name="synthetic_scenario_comparison.csv", mime="text/csv")


def show_evaluation():
    page_header("How well do the models perform?", "Review what each model predicts and its accuracy on unseen synthetic sites.")
    metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
    descriptions = {
        "suitability": ("Site suitability", "How favourable the simulated soil and climate are for planting."),
        "species": ("Species survival", "The simulated fraction of a species surviving after three years."),
        "recovery": ("Vegetation recovery", "The modelled vegetation cover at a given plantation age."),
    }
    for name, col in zip(descriptions, st.columns(3, gap="small")):
        label, detail = descriptions[name]
        results = metrics[name]
        with col:
            st.markdown(f"**{label}**")
            st.metric("Average prediction error", f"{results['mae_percentage_points']:.2f} pp")
            st.caption(detail)
            st.write(f"R² score: **{results['r2']:.3f}**")
    st.info("Lower error is better; an R² score closer to 1 means the model explains more of the variation in its held-out data. These scores do not measure real ecological accuracy.")

    st.subheader("How the recommendation works")
    for label, content in [
        ("Assess land", "The suitability model considers temperature, rainfall, soil and terrain, with an eligibility safeguard for protected or unsuitable land categories."),
        ("Rank species", "A second model predicts three-year survival for each illustrative species at the selected site."),
        ("Compare strategies", "The recovery model predicts annual vegetation cover for candidate mixtures. A discrete search ranks them by their time to the chosen cover target."),
    ]:
        st.markdown(f"**{label}**")
        st.write(content)
    with st.expander("Technical training and validation details"):
        table = pd.DataFrame([{
            "Model": descriptions[name][0], "Algorithm": "Random Forest regression",
            "MAE (percentage points)": round(m["mae_percentage_points"], 2),
            "R²": round(m["r2"], 3), "Training sites": m["train_sites"],
            "Test sites": m["test_sites"], "Training rows": m["train_rows"],
            "Test rows": m["test_rows"],
        } for name, m in metrics.items()])
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.caption("All records for a held-out site are excluded from training. This prevents records from the same synthetic site leaking into the test set.")


def show_data():
    page_header("Explore the training data", "See the generated records used by the three ML models.")
    st.info("These CSVs were generated by generate_data.py. They are not records of real plantations or measured environmental conditions.")
    datasets = [
        ("Generated locations", "sites.csv", "Environmental attributes and illustrative suitability labels."),
        ("Species trials", "species_trials.csv", "Simulated three-year survival records for candidate species."),
        ("Recovery trajectories", "recovery.csv", "Simulated vegetation cover from year 0 to year 30 for candidate strategies."),
    ]
    for label, file, description in datasets:
        path = DATA_DIR / file
        frame = pd.read_csv(path)
        st.subheader(label)
        st.caption(f"{len(frame):,} records · {description}")
        st.dataframe(frame.head(10), hide_index=True, use_container_width=True)
        st.download_button(f"Download {label.lower()} (CSV)", path.read_bytes(),
                           file_name=file, mime="text/csv", key=file)
        st.divider()


def show_assistant():
    page_header("AI Assistant", "Ask questions about sites, tree species and simulated recovery plans.")
    st.caption(f"Current site: {site_id} · Only synthetic project data is shared with Groq when you send a message.")
    c1, c2, c3 = st.columns(3)
    target = c1.slider("Target vegetation cover (%)", 40, 95, 70, step=5, key="chat_target")
    maintenance = c2.selectbox("Maintenance", ["Basic", "Enhanced"], key="chat_maintenance")
    min_species = c3.selectbox("Minimum species", [2, 3, 4], key="chat_species")
    histories = st.session_state.setdefault("assistant_histories", {})
    history_key = (str(site_id), target, maintenance, min_species, model_version, data_version)
    history = histories.setdefault(history_key, [])
    if st.button("Clear conversation", key="clear_assistant"):
        history.clear()
    st.caption("Try: Why is this site suitable? Which species rank highest? How does the mixed plan compare with the baseline?")
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Ask about afforestation…", max_chars=2000)
    if not question:
        return
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            from assistant import ask_assistant
            with st.spinner("Reviewing site data and plantation strategies…"):
                context = {
                    "synthetic": True,
                    "selected_site": site,
                    "eligible": bool(allowed),
                    "highest_scoring_eligible_sites": eligible.head(10)[["site_id", "predicted_suitability"]].to_dict("records"),
                    "target_cover_pct": target,
                    "maintenance": maintenance,
                    "minimum_species": min_species,
                }
                if allowed:
                    base, best, candidates, ranking = run_planner(site, target, maintenance, min_species, model_version)
                    def summarize(result):
                        return {"species_mix": list(result["mix"]), "density_stems_per_ha": result["density"], "years_to_target": result["years_to_target"], "cover_at_year_30_pct": result["cover_at_30"], "annual_cover_pct": dict(zip(map(str, YEARS), map(float, result["curve"])))}
                    context.update(baseline=summarize(base), best_tested_mix=summarize(best), candidates_tested=len(candidates), species_survival=ranking[["species", "survival_3yr_pct"]].to_dict("records"))
                else:
                    context["planning_status"] = "Excluded; no plantation plan available."
                context["model_metrics"] = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
                # Convert NumPy/Pandas scalars and missing values to JSON-compatible data.
                payload = pd.Series(context, dtype=object).to_json(force_ascii=False)
                answer = ask_assistant(question, context=payload, history=history)
            st.markdown(answer)
            history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status == 429:
                st.error("Groq rate limit reached. Try again later.")
            elif status in (401, 403):
                st.error("Groq access failed. Check your API key and account permissions.")
            else:
                st.error(f"Assistant unavailable ({type(exc).__name__}). Check your .env, model availability and internet connection.")


if page == "Explore sites":
    show_explorer()
elif page == "Plan a plantation":
    show_plan()
elif page == "AI Assistant":
    show_assistant()
elif page == "Model results":
    show_evaluation()
else:
    show_data()
