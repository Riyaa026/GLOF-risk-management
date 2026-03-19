

# ══════════════════════════════════════════════════════════════════════
# VIEW 1: BASIN OVERVIEW MAP
# ══════════════════════════════════════════════════════════════════════
if view == "Basin Overview":
    st.header("Upper Teesta Basin — Glacial Lake Inventory")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Lakes", len(lakes))
    c2.metric("High Risk", exposure["high_risk_lakes"])
    c3.metric("Medium Risk", exposure["medium_risk_lakes"])
    c4.metric("Low Risk", exposure["low_risk_lakes"])
    c5.metric("Mean Elevation", f"{int(lakes.elevation_m.mean())} m")

    tcol1, tcol2, tcol3, tcol4, tcol5 = st.columns(5)
    show_rivers = tcol1.toggle("Rivers", value=True)
    show_roads = tcol2.toggle("Roads", value=True)
    show_settlements = tcol3.toggle("Settlements", value=True)
    show_inundation = tcol4.toggle("Flood Zones", value=False)
    selected_lake_filter = tcol5.selectbox(
        "Highlight Lake", ["All"] + sorted(lakes.lake_id.tolist()), index=0
    )

    center_lat = lakes.Latitude.mean()
    center_lon = lakes.Longitude.mean()
    m = make_sat_map([center_lat, center_lon], zoom=10)
    m.fit_bounds([[27.0, 88.0], [28.5, 89.0]])

    if show_rivers:
        for rn, rd in rivers.items():
            weight = {1: 4, 2: 3, 3: 2}.get(rd["order"], 2)
            folium.PolyLine(
                rd["coords"], color="#00bfff", weight=weight, opacity=0.7,
                tooltip=rn, dash_array="5" if rd["order"] >= 3 else None,
            ).add_to(m)

    if show_roads:
        for rname, rd in roads.items():
            color = "#ffdd00" if rd["type"] == "national_highway" else "#ffffff"
            weight = 3 if rd["type"] == "national_highway" else 2
            folium.PolyLine(
                rd["coords"], color=color, weight=weight, opacity=0.7,
                dash_array="8 4" if rd["type"] == "district_road" else None,
                tooltip=f"{rname} ({rd['length_km']} km)",
            ).add_to(m)

    if show_inundation:
        for feat in inundation["features"]:
            hp = feat["properties"]["hazard_prob"]
            lid = feat["properties"]["lake_id"]
            folium.GeoJson(
                feat,
                style_function=lambda f, hp=hp: {
                    "fillColor": hazard_color(hp), "color": hazard_color(hp),
                    "weight": 0.5, "fillOpacity": 0.20, "opacity": 0.4,
                },
                tooltip=f"Flood zone: {lid} (p={hp:.2f})",
            ).add_to(m)

    for feat in lake_polys["features"]:
        props = feat["properties"]
        lid = props["lake_id"]
        hp = props["hazard_prob"]
        outline = hazard_outline(hp)
        fill = hazard_color(hp)

        is_selected = selected_lake_filter == lid
        highlight = selected_lake_filter == "All" or is_selected
        weight = 3.5 if is_selected else 2
        fill_opacity = 0.6 if highlight else 0.3

        popup_html = (
            f'<div style="font-family:monospace;font-size:12px;min-width:200px;'
            f'background:#111;color:#eee;padding:8px;border-radius:4px;">'
            f'<b style="font-size:14px">{lid}</b><br>'
            f'Hazard: <b style="color:{outline}">{hazard_label(hp)} ({hp:.2f})</b><br>'
            f'Area: {props["area_ha"]:.1f} ha<br>'
            f'Elevation: {props["elevation_m"]:.0f} m<br>'
            f'Type: {props["lake_type"]}<br>'
            f'Lat: {props["lat"]:.4f}N, Lon: {props["lon"]:.4f}E'
            f'</div>'
        )

        folium.GeoJson(
            feat,
            style_function=lambda f, c=fill, o=outline, w=weight, fo=fill_opacity: {
                "fillColor": c, "color": o, "weight": w,
                "fillOpacity": fo, "opacity": 1.0,
            },
            highlight_function=lambda f: {
                "weight": 5, "fillOpacity": 0.85, "color": "#ffffff",
            },
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{lid} — {hazard_label(hp)} ({hp:.2f})",
        ).add_to(m)

    if show_settlements:
        for _, s in settlements.iterrows():
            icon_color = "red" if s["type"] == "town" else "orange"
            folium.Marker(
                [s.lat, s.lon],
                popup=f"<b>{s['name']}</b><br>Pop: {s['pop']:,}<br>Type: {s['type']}",
                tooltip=s["name"],
                icon=folium.Icon(color=icon_color, icon="home", prefix="fa"),
            ).add_to(m)

    legend_html = """
    <div style="position:fixed;bottom:30px;left:50px;z-index:1000;
         background:rgba(10,10,30,0.85);border:1px solid #444;border-radius:8px;
         padding:10px 14px;font-size:12px;color:#eee;font-family:monospace;">
        <b>Hazard Level</b><br>
        <span style="color:#ff4444">&#9632;</span> High (&gt;0.66)<br>
        <span style="color:#ffaa00">&#9632;</span> Medium (0.33-0.66)<br>
        <span style="color:#00cc66">&#9632;</span> Low (&lt;0.33)<br>
        <span style="color:#00bfff">&#9473;</span> River<br>
        <span style="color:#ffdd00">&#9548;</span> Road
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    map_data = st_folium(m, width="100%", height=620, returned_objects=["last_object_clicked"])

    clicked = map_data.get("last_object_clicked") if map_data else None
    if clicked:
        clat = clicked.get("lat")
        clon = clicked.get("lng")
        if clat and clon:
            dists = np.sqrt((lakes.Latitude - clat)**2 + (lakes.Longitude - clon)**2)
            idx = dists.idxmin()
            sel = lakes.iloc[idx]
            if dists[idx] < 0.15:
                lid = sel.lake_id
                st.divider()
                hcl = "hazard-high" if sel.hazard_prob > 0.66 else ("hazard-medium" if sel.hazard_prob > 0.33 else "hazard-low")
                st.markdown(f'<div class="lake-header">{lid} — <span class="{hcl}">{hazard_label(sel.hazard_prob)}</span></div>', unsafe_allow_html=True)
                dc1, dc2, dc3, dc4 = st.columns(4)
                dc1.metric("Hazard Probability", f"{sel.hazard_prob:.3f}")
                dc2.metric("Area", f"{sel.lake_area_ha:.1f} ha")
                dc3.metric("Elevation", f"{sel.elevation_m:.0f} m")
                dc4.metric("Lake Type", sel.lake_type)
                if lid in drainage:
                    dr = drainage[lid]
                    dc5, dc6, dc7, dc8 = st.columns(4)
                    dc5.metric("Flood Distance", f"{dr['total_distance_km']} km")
                    dc6.metric("Wave Speed", f"{dr['wave_speed_ms']} m/s")
                    dc7.metric("Arrival Time", f"{int(dr['arrival_time_min'])} min")
                    dc8.metric("Affected", ", ".join(dr["affected_settlements"]) if dr["affected_settlements"] else "None")


# ══════════════════════════════════════════════════════════════════════
# VIEW 2: PROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════
elif view == "Processing Pipeline":
    st.header("TG-U-Net Processing Pipeline")

    sel_id = st.selectbox("Select Lake", top_lake_ids, index=0)
    sel_lake = lakes[lakes.lake_id == sel_id].iloc[0]

    st.markdown(f"**{sel_id}** — {sel_lake.Latitude:.3f}N, {sel_lake.Longitude:.3f}E — "
                f"Hazard: **{hazard_label(sel_lake.hazard_prob)}** ({sel_lake.hazard_prob:.3f})")

    stages = [
        ("optical",   "Optical (B4-B3-B2)",     "viridis"),
        ("sar",       "SAR C-Band",              "gray"),
        ("dem",       "DEM (Elevation)",          "terrain"),
        ("slope",     "Slope",                    "YlOrRd"),
        ("ndwi",      "NDWI Water Index",         "RdYlBu"),
        ("pred",      "TG-U-Net Prediction",      "hot"),
        ("mask",      "Binary Water Mask",         "Blues"),
        ("hazard",    "Hazard Zone (Buffer)",      "YlOrRd"),
    ]

    st.markdown("#### Stage Outputs")
    row1 = st.columns(4)
    row2 = st.columns(4)

    for i, (stage_key, stage_name, cmap_name) in enumerate(stages):
        col = row1[i] if i < 4 else row2[i-4]
        fpath = chip_dir / f"{sel_id}_{stage_key}.npy"
        if fpath.exists():
            arr = np.load(fpath)
            fig, ax = plt.subplots(1, 1, figsize=(3, 3), dpi=100)
            fig.patch.set_facecolor("#0e1117")
            ax.set_facecolor("#0e1117")
            if stage_key == "optical" and arr.ndim == 3:
                ax.imshow(arr.astype(np.uint8))
            else:
                if arr.ndim == 3:
                    arr = arr[:, :, 0]
                im = ax.imshow(arr, cmap=cmap_name)
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            if stage_key in ("pred", "mask", "hazard"):
                mask_path = chip_dir / f"{sel_id}_lake_mask.npy"
                if mask_path.exists():
                    lm = np.load(mask_path)
                    ax.contour(lm, levels=[0.5], colors='cyan', linewidths=0.8, alpha=0.6)
            ax.set_title(stage_name, fontsize=8, color="white", pad=3)
            ax.axis("off")
            plt.tight_layout(pad=0.5)
            col.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            col.info(f"No data: {stage_key}")

    st.markdown("#### Pipeline Architecture")
    st.markdown("""
    ```
    Optical (B4-B3-B2) ─┐
    SAR C-Band ──────────┤
    DEM (SRTM 30m) ──────┤──> TG-U-Net Encoder (ResNet) ──> Temporal+Gate Attn
    Slope ───────────────┘                                        │
                                                                  v
                    Logistic Reg (23 Features) ──> Hazard ──> Decoder ──> Binary Mask
                                                      │
                                                      v
                                                Risk Map + Routing
    ```
    """)


# ══════════════════════════════════════════════════════════════════════
# VIEW 3: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════
elif view == "Model Performance":
    st.header("Model Evaluation & Comparison")

    tab1, tab2, tab3 = st.tabs(["Training Curves", "Metrics", "Model Comparison"])

    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=history.epoch, y=history.train_loss, name="Train Loss", line=dict(color="#3498db")))
        fig.add_trace(go.Scatter(x=history.epoch, y=history.val_loss, name="Val Loss", line=dict(color="#e74c3c")))
        fig.add_trace(go.Scatter(x=history.epoch, y=history.train_iou, name="Train IoU", line=dict(color="#2ecc71"), yaxis="y2"))
        fig.add_trace(go.Scatter(x=history.epoch, y=history.val_iou, name="Val IoU", line=dict(color="#f39c12"), yaxis="y2"))
        fig.update_layout(
            title="Training History",
            xaxis_title="Epoch",
            yaxis=dict(title="Loss", side="left"),
            yaxis2=dict(title="IoU", side="right", overlaying="y"),
            template="plotly_dark", height=400,
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig, use_container_width=True)

        fig_lr = go.Figure()
        fig_lr.add_trace(go.Scatter(x=history.epoch, y=history.learning_rate, fill="tozeroy", line=dict(color="#9b59b6")))
        fig_lr.update_layout(title="Learning Rate Schedule", xaxis_title="Epoch", yaxis_title="LR", template="plotly_dark", height=250)
        st.plotly_chart(fig_lr, use_container_width=True)

    with tab2:
        st.subheader("Segmentation Metrics")
        mc1, mc2 = st.columns(2)
        with mc1:
            st.markdown("**Standard Evaluation**")
            for k, v in metrics["standard"].items():
                st.metric(k.upper(), f"{v:.3f}")
        with mc2:
            st.markdown("**Monsoon Robustness**")
            for k, v in metrics["monsoon_robustness"].items():
                st.metric(k.upper(), f"{v:.3f}")

        st.subheader("Confusion Matrices")
        cm1, cm2 = st.columns(2)
        for label, cm_data, col in [
            ("Standard", metrics["confusion_matrix"], cm1),
            ("Monsoon", metrics["monsoon_confusion_matrix"], cm2),
        ]:
            vals = [[cm_data["TP"], cm_data["FP"]], [cm_data["FN"], cm_data["TN"]]]
            fig_cm = go.Figure(data=go.Heatmap(
                z=vals, x=["Predicted +", "Predicted -"],
                y=["Actual +", "Actual -"],
                text=[[str(v) for v in row] for row in vals],
                texttemplate="%{text}", colorscale="Blues", showscale=False,
            ))
            fig_cm.update_layout(title=f"{label} Confusion Matrix", template="plotly_dark", height=300, xaxis=dict(side="bottom"))
            col.plotly_chart(fig_cm, use_container_width=True)

    with tab3:
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(name="IoU", x=comparison.Model, y=comparison.IoU, marker_color=["#5dade2","#5dade2","#5dade2","#e74c3c"]))
        fig_comp.add_trace(go.Bar(name="F1", x=comparison.Model, y=comparison.F1, marker_color=["#85c1e9","#85c1e9","#85c1e9","#f1948a"]))
        fig_comp.update_layout(title="Model Comparison", yaxis_title="Score", barmode="group", template="plotly_dark", height=400)
        st.plotly_chart(fig_comp, use_container_width=True)
        st.dataframe(comparison.set_index("Model"), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════
# VIEW 4: HEC-RAS FLOOD ANALYSIS
# ══════════════════════════════════════════════════════════════════════
elif view == "HEC-RAS Flood Analysis":
    st.header("HEC-RAS Style Flood Routing & Inundation")

    sel_id = st.selectbox("Select Source Lake", top_lake_ids, index=0)
    sel_lake = lakes[lakes.lake_id == sel_id].iloc[0]

    if sel_id not in drainage:
        st.warning("No drainage data for this lake.")
        st.stop()

    dr = drainage[sel_id]
    hcl = "hazard-high" if sel_lake.hazard_prob > 0.66 else ("hazard-medium" if sel_lake.hazard_prob > 0.33 else "hazard-low")
    st.markdown(f'<div class="lake-header">{sel_id} — <span class="{hcl}">HAZARD {hazard_label(sel_lake.hazard_prob)} ({sel_lake.hazard_prob:.3f})</span></div>', unsafe_allow_html=True)

    kc1, kc2, kc3, kc4 = st.columns(4)
    kc1.metric("Flood Route", f"{dr['total_distance_km']} km")
    kc2.metric("Wave Speed", f"{dr['wave_speed_ms']} m/s")
    kc3.metric("Arrival Time", f"{int(dr['arrival_time_min'])} min")
    kc4.metric("Affected", ", ".join(dr["affected_settlements"]) or "None")

    st.subheader("Flood Inundation Map")

    fm = make_sat_map([sel_lake.Latitude, sel_lake.Longitude], zoom=11)

    for rn, rd in rivers.items():
        w = {1: 3, 2: 2, 3: 1.5}.get(rd["order"], 1)
        folium.PolyLine(rd["coords"], color="#00bfff", weight=w, opacity=0.5).add_to(fm)

    for rname, rd in roads.items():
        color = "#ffdd00" if rd["type"] == "national_highway" else "#ffffff"
        folium.PolyLine(rd["coords"], color=color, weight=1.5, opacity=0.4, dash_array="4 4").add_to(fm)

    for feat in inundation["features"]:
        if feat["properties"]["lake_id"] == sel_id:
            coords = feat["geometry"]["coordinates"][0]
            folium.GeoJson(feat, style_function=lambda f: {
                "fillColor": "#3498db", "color": "#2980b9", "weight": 1.5, "fillOpacity": 0.18, "opacity": 0.5,
            }, tooltip="Flood zone - Shallow (<1m)").add_to(fm)

            center_lon = np.mean([c[0] for c in coords[:-1]])
            center_lat = np.mean([c[1] for c in coords[:-1]])
            inner_coords = [[center_lon+(c[0]-center_lon)*0.55, center_lat+(c[1]-center_lat)*0.55] for c in coords]
            folium.GeoJson(
                {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [inner_coords]}, "properties": {"depth": "medium"}},
                style_function=lambda f: {"fillColor": "#2471a3", "color": "#1a5276", "weight": 1, "fillOpacity": 0.35, "opacity": 0.6},
                tooltip="Flood zone - Medium (1-3m)",
            ).add_to(fm)

            core_coords = [[center_lon+(c[0]-center_lon)*0.2, center_lat+(c[1]-center_lat)*0.2] for c in coords]
            folium.GeoJson(
                {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [core_coords]}, "properties": {"depth": "deep"}},
                style_function=lambda f: {"fillColor": "#1a5276", "color": "#0b2545", "weight": 1, "fillOpacity": 0.5, "opacity": 0.7},
                tooltip="Flood zone - Deep (>3m)",
            ).add_to(fm)
            break

    folium.PolyLine(dr["path"], color="#ff4444", weight=3, opacity=0.85, dash_array="6 4", tooltip="Flood routing path").add_to(fm)

    for feat in lake_polys["features"]:
        if feat["properties"]["lake_id"] == sel_id:
            folium.GeoJson(feat, style_function=lambda f: {
                "fillColor": "#00e5ff", "color": "#ffffff", "weight": 3, "fillOpacity": 0.7,
            }, tooltip=f"Source: {sel_id}").add_to(fm)
            break

    for _, s in settlements.iterrows():
        is_affected = s["name"] in dr["affected_settlements"]
        icon_color = "red" if is_affected else "gray"
        folium.Marker(
            [s.lat, s.lon],
            tooltip=f"{'!! ' if is_affected else ''}{s['name']} (pop: {s['pop']:,})",
            icon=folium.Icon(color=icon_color, icon="warning" if is_affected else "home", prefix="fa"),
        ).add_to(fm)

    for i, xs in enumerate(dr["cross_sections"]):
        folium.CircleMarker(
            [xs["lat"], xs["lon"]], radius=5,
            color="#ffaa00", fill=True, fill_color="#ffaa00",
            tooltip=f"XS-{i+1} ({xs['distance_km']} km) - depth: {xs['flood_depth_m']} m",
        ).add_to(fm)

    flood_legend = """
    <div style="position:fixed;bottom:30px;left:50px;z-index:1000;
         background:rgba(10,10,30,0.85);border:1px solid #444;border-radius:8px;
         padding:10px 14px;font-size:11px;color:#eee;font-family:monospace;">
        <b>Flood Depth</b><br>
        <span style="color:#1a5276">&#9632;</span> Deep (&gt;3 m)<br>
        <span style="color:#2471a3">&#9632;</span> Medium (1-3 m)<br>
        <span style="color:#3498db">&#9632;</span> Shallow (&lt;1 m)<br>
        <span style="color:#ff4444">&#9548;</span> Routing path<br>
        <span style="color:#ffaa00">&#9679;</span> Cross-section<br>
        <span style="color:#00e5ff">&#9632;</span> Source lake
    </div>
    """
    fm.get_root().html.add_child(folium.Element(flood_legend))

    st_folium(fm, width="100%", height=560)

    # Cross-section profiles
    st.subheader("Channel Cross-Sections")
    xs_data = dr["cross_sections"]
    n_xs = len(xs_data)
    cols_per_row = 4
    for row_start in range(0, n_xs, cols_per_row):
        cols = st.columns(cols_per_row)
        for j in range(cols_per_row):
            idx = row_start + j
            if idx >= n_xs:
                break
            xs = xs_data[idx]
            fig_xs = go.Figure()
            fig_xs.add_trace(go.Scatter(
                x=xs["station_m"], y=xs["elevation_m"],
                fill="tozeroy", fillcolor="rgba(139,119,101,0.4)",
                line=dict(color="#8b7765", width=2), name="Channel Bed",
            ))
            fig_xs.add_trace(go.Scatter(
                x=[xs["station_m"][0], xs["station_m"][-1]],
                y=[xs["water_surface_m"], xs["water_surface_m"]],
                line=dict(color="#3498db", width=2, dash="dash"), name="Water Surface",
            ))
            water_y = [min(e, xs["water_surface_m"]) for e in xs["elevation_m"]]
            fig_xs.add_trace(go.Scatter(
                x=xs["station_m"], y=water_y,
                fill="tonexty", fillcolor="rgba(52,152,219,0.35)",
                line=dict(color="rgba(0,0,0,0)"), showlegend=False,
            ))
            fig_xs.update_layout(
                title=f"XS-{idx+1} @ {xs['distance_km']} km",
                xaxis_title="Station (m)", yaxis_title="Elevation (m)",
                template="plotly_dark", height=280,
                margin=dict(l=40, r=10, t=40, b=40),
                showlegend=False,
            )
            cols[j].plotly_chart(fig_xs, use_container_width=True)

    # Longitudinal profile
    st.subheader("Longitudinal Flood Profile")
    distances = [xs["distance_km"] for xs in xs_data]
    bed_elevs = [min(xs["elevation_m"]) for xs in xs_data]
    water_elevs = [xs["water_surface_m"] for xs in xs_data]
    depths = [xs["flood_depth_m"] for xs in xs_data]

    fig_long = go.Figure()
    fig_long.add_trace(go.Scatter(x=distances, y=bed_elevs, fill="tozeroy", fillcolor="rgba(139,119,101,0.3)", line=dict(color="#8b7765", width=2), name="Channel Bed"))
    fig_long.add_trace(go.Scatter(x=distances, y=water_elevs, line=dict(color="#3498db", width=3), name="Water Surface"))
    fig_long.add_trace(go.Bar(x=distances, y=depths, name="Flood Depth (m)", marker_color="rgba(52,152,219,0.5)", yaxis="y2", width=0.3))
    fig_long.update_layout(
        title="Longitudinal Profile - Flood Routing",
        xaxis_title="Distance from Source (km)",
        yaxis=dict(title="Elevation (m)", side="left"),
        yaxis2=dict(title="Flood Depth (m)", side="right", overlaying="y", range=[0, max(depths)*2]),
        template="plotly_dark", height=400,
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig_long, use_container_width=True)

    # Breach data
    vol_df = pd.read_csv(DATA / "volume_estimates.csv")
    breach_df = pd.read_csv(DATA / "breach_model.csv")
    vol_row = vol_df[vol_df.lake_id == sel_id]
    breach_row = breach_df[breach_df.lake_id == sel_id]

    if not vol_row.empty and not breach_row.empty:
        st.subheader("Dam Breach Parameters")
        v = vol_row.iloc[0]
        b = breach_row.iloc[0]
        bc1, bc2, bc3, bc4, bc5 = st.columns(5)
        bc1.metric("Volume (mean)", f"{v.volume_mean_Mm3:.4f} Mm3")
        bc2.metric("Dam Height", f"{b.dam_height_m:.1f} m")
        bc3.metric("Peak Discharge", f"{b.peak_discharge_m3s:.0f} m3/s")
        bc4.metric("Breach Width", f"{b.breach_width_m:.1f} m")
        bc5.metric("Failure Time", f"{b.failure_time_s:.0f} s")

        t_fail = b.failure_time_s
        q_peak = b.peak_discharge_m3s
        t = np.linspace(0, t_fail * 3, 200)
        q = np.where(t < t_fail, q_peak * (t / t_fail), q_peak * np.exp(-1.5 * (t - t_fail) / t_fail))
        fig_hydro = go.Figure()
        fig_hydro.add_trace(go.Scatter(x=t/60, y=q, fill="tozeroy", fillcolor="rgba(231,76,60,0.3)", line=dict(color="#e74c3c", width=2), name="Discharge"))
        fig_hydro.add_vline(x=t_fail/60, line=dict(color="#f39c12", dash="dash"), annotation_text="Breach complete")
        fig_hydro.update_layout(title="Breach Outflow Hydrograph", xaxis_title="Time (min)", yaxis_title="Discharge (m3/s)", template="plotly_dark", height=350)
        st.plotly_chart(fig_hydro, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════
# VIEW 5: DATASET & PREPROCESSING
# ══════════════════════════════════════════════════════════════════════
elif view == "Dataset and Preprocessing":
    st.header("Dataset Description & Preprocessing Pipeline")
    st.markdown("*Reference documentation for research paper methodology section.*")

    st.subheader("1. Study Area")
    sa1, sa2 = st.columns([2, 1])
    with sa1:
        st.markdown("""
**Region**: Upper Teesta River Basin, North Sikkim, Eastern Himalayas, India

**Geographical Bounds**:
- Latitude: 27.0 N to 28.5 N
- Longitude: 88.0 E to 89.0 E
- Elevation range: 3,546 to 5,821 m a.s.l.

**Total glacial lakes inventoried**: 94 (from 2,652 Himalayan lakes in the parent dataset)

The Teesta basin drains approximately 12,370 sq km and is characterized by steep topographic
gradients (>30 deg mean slope), extensive glacier coverage above 4,500 m, and a monsoon-dominated
precipitation regime (June to September). The basin experienced documented GLOF events in
1968 (South Lhonak) and 2023 (South Lhonak), making it a critical study area.

**Key tributaries**: Lachen Chu, Lachung Chu, Zemu Chu, Rangyong Chu

**Downstream settlements at risk**: Chungthang (pop. 3,200), Mangan (pop. 4,800),
Dikchu (pop. 2,400), Lachen (pop. 1,250), Singhik (pop. 1,100), Lachung (pop. 980),
Rangrang (pop. 650)
        """)
    with sa2:
        mini = make_sat_map([27.7, 88.5], zoom=9)
        mini.fit_bounds([[27.0, 88.0], [28.5, 89.0]])
        folium.Rectangle(bounds=[[27.0, 88.0], [28.5, 89.0]], color="#00ff88", weight=2, fill=False, tooltip="Study Area Bounds").add_to(mini)
        st_folium(mini, width=350, height=300)

    st.divider()

    st.subheader("2. Source Datasets")
    ds_data = [
        {"Dataset": "Sentinel-2 L2A", "Source": "Copernicus / GEE", "Resolution": "10 m", "Bands": "B2, B3, B4, B8, B11, B12", "Period": "2020-2023", "Purpose": "Optical NDWI, water delineation"},
        {"Dataset": "Sentinel-1 GRD", "Source": "Copernicus / GEE", "Resolution": "10 m", "Bands": "VV, VH (IW mode)", "Period": "2020-2023", "Purpose": "SAR backscatter, cloud-free water detection"},
        {"Dataset": "Copernicus GLO-30 DEM", "Source": "Copernicus / GEE", "Resolution": "30 m", "Bands": "Elevation, Slope (derived)", "Period": "Static", "Purpose": "Topographic prior (Wp), terrain constraints"},
        {"Dataset": "WorldPop 2020", "Source": "WorldPop / GEE", "Resolution": "100 m", "Bands": "Population density", "Period": "2020", "Purpose": "Exposure analysis"},
        {"Dataset": "OpenStreetMap", "Source": "Overpass API", "Resolution": "Vector", "Bands": "Roads, settlements", "Period": "Current", "Purpose": "Infrastructure exposure"},
        {"Dataset": "Himalayan Lake Inventory", "Source": "ICIMOD / Literature", "Resolution": "Tabular", "Bands": "23 features per lake", "Period": "2020-2023", "Purpose": "Hazard probability (logistic regression)"},
    ]
    st.dataframe(pd.DataFrame(ds_data), use_container_width=True, hide_index=True)

    st.divider()

    st.subheader("3. Lake Inventory - Feature Description")
    st.markdown("The hazard model uses **23 features** per glacial lake fed into a logistic regression classifier (sklearn Pipeline: StandardScaler + OneHotEncoder + LogisticRegression).")
    feat_desc = [
        {"Feature": "Latitude / Longitude", "Type": "Float", "Description": "Geographic coordinates of lake centroid"},
        {"Feature": "Lake_area_calculated_ha", "Type": "Float", "Description": "Lake surface area in hectares"},
        {"Feature": "Elevation_m", "Type": "Float", "Description": "Lake surface elevation (m a.s.l.) from DEM"},
        {"Feature": "Lake_type_simplified", "Type": "Categorical", "Description": "Moraine-dammed / Ice-contact / Supraglacial / Other"},
        {"Feature": "nearest_glacier_dist_m", "Type": "Float", "Description": "Distance to nearest glacier terminus (meters)"},
        {"Feature": "glacier_area_total_ha", "Type": "Float", "Description": "Total upstream glacier area"},
        {"Feature": "expansion_rate_m2_yr", "Type": "Float", "Description": "Lake area expansion rate (m2/year)"},
        {"Feature": "dam_freeboard_m", "Type": "Float", "Description": "Estimated moraine dam freeboard (m)"},
        {"Feature": "mean_slope_surroundings", "Type": "Float", "Description": "Mean slope within 500m buffer"},
        {"Feature": "Hazard_Prob", "Type": "Float [0-1]", "Description": "Output: P(GLOF) from logistic regression"},
    ]
    st.dataframe(pd.DataFrame(feat_desc), use_container_width=True, hide_index=True)

    st.markdown(f"""
**Lake Statistics in Study Area** (n={len(lakes)}):
- Area range: {lakes.lake_area_ha.min():.2f} to {lakes.lake_area_ha.max():.2f} ha (mean: {lakes.lake_area_ha.mean():.2f} ha)
- Elevation range: {lakes.elevation_m.min():.0f} to {lakes.elevation_m.max():.0f} m (mean: {lakes.elevation_m.mean():.0f} m)
- Hazard probability: {lakes.hazard_prob.min():.3f} to {lakes.hazard_prob.max():.3f}
- Risk: **{exposure['high_risk_lakes']}** High, **{exposure['medium_risk_lakes']}** Medium, **{exposure['low_risk_lakes']}** Low
    """)

    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(x=lakes.hazard_prob, nbinsx=30, marker_color="#3498db", opacity=0.8, name="Lakes"))
    fig_dist.add_vline(x=0.33, line=dict(color="#00cc66", dash="dash"), annotation_text="Low/Med")
    fig_dist.add_vline(x=0.66, line=dict(color="#ff4444", dash="dash"), annotation_text="Med/High")
    fig_dist.update_layout(title="Hazard Probability Distribution (94 Lakes)", xaxis_title="Hazard Probability", yaxis_title="Count", template="plotly_dark", height=300)
    st.plotly_chart(fig_dist, use_container_width=True)

    st.divider()

    st.subheader("4. Preprocessing Pipeline")
    st.markdown("""
#### 4.1 Satellite Image Acquisition (GEE)

| Step | Description |
|------|-------------|
| **Cloud masking** | Sentinel-2 QA60 band - remove pixels with cloud/cirrus flags (bits 10-11) |
| **Temporal compositing** | Median composite over date range - removes residual clouds |
| **Cloud filter** | Pre-filter scenes with CLOUDY_PIXEL_PERCENTAGE < 30% |
| **Spatial clipping** | Clip to AOI bounding box |
| **Tiled download** | Split AOI into 6x6 grid, download each tile as NPY, stitch |

#### 4.2 SAR Processing

| Step | Description |
|------|-------------|
| **Orbit correction** | GRD products with applied orbit file |
| **Speckle reduction** | Lee filter (5x5 window) on VV/VH channels |
| **Temporal mean** | Mean composite for stable backscatter |
| **Water detection** | Low VV (<-17 dB) or VH (<-22 dB) indicates open water |

#### 4.3 DEM Processing

| Step | Description |
|------|-------------|
| **Source** | Copernicus GLO-30 DEM (30m posting) |
| **Slope derivation** | Computed from gradient |
| **Topographic prior** | Wp = sigmoid(-slope/10 + bias) - low on steep terrain |

#### 4.4 Pseudo-Label Generation (NDWI)

```
NDWI = (B3_Green - B8_NIR) / (B3_Green + B8_NIR + eps)

Water mask = (NDWI > 0.3) AND (Elevation > 3500m) AND (Slope < 25 deg)

Post-processing:
  1. Connected component analysis - remove objects < 8 pixels
  2. Morphological opening (1 iter) - remove noise
  3. Morphological closing (1 iter) - fill small holes
```

#### 4.5 Chip Extraction

| Parameter | Value |
|-----------|-------|
| Chip size | 256 x 256 pixels |
| Stride | 128 pixels (50% overlap) |
| Resolution | 12.5 m/pixel |
| Skip criterion | <50% valid (finite) pixels |
| Total chips | ~150 (balanced: 40% water, 60% non-water) |
| Split | 70% train / 15% val / 15% test |

#### 4.6 Normalization

Z-score normalization per modality (channel-wise): x_norm = (x - mu) / (sigma + 1e-6).
Statistics computed on training set only, applied to val/test.

#### 4.7 Data Augmentation (training only)

| Augmentation | Probability | Description |
|--------------|-------------|-------------|
| Horizontal flip | 50% | Flip along width axis |
| Random rotation | 75% | k x 90 deg rotation |
| Gamma speckle | 50% | Multiplicative Gamma noise on SAR (L=4 looks) |
    """)

    st.divider()

    st.subheader("5. Model Architecture - TG-U-Net")
    st.markdown("""
**Topography-Guided U-Net (TG-U-Net)** - a physics-informed semantic segmentation model
for glacial lake detection from multi-modal satellite imagery.

| Component | Specification |
|-----------|---------------|
| **Encoder** | ResNet-style blocks (3 -> 64 -> 128 -> 256 -> 512) with batch normalization |
| **Decoder** | Transposed convolutions with skip connections |
| **Input branches** | 3 separate: Optical (6ch), SAR (2ch), DEM (2ch) |
| **Fusion** | Gated attention on SAR confidence x optical features |
| **Topographic prior** | Wp = sigmoid(-slope_normalized) - penalizes predictions on slopes >24 deg |
| **SAR confidence** | C_sar = sigmoid(VV_norm + VH_norm) |
| **Output** | 1-channel sigmoid probability map (256x256) |
| **Parameters** | ~13.5M |

**Loss Function**: L_total = L_IoU + lambda * L_topo + alpha * L_BCE+Dice

- L_IoU: Soft Intersection-over-Union loss
- L_topo: Topographic penalty (mean of predictions on steep non-water terrain)
- L_BCE+Dice: Binary cross-entropy + Dice loss
- lambda = 0.1, alpha = 0.5

**Training Configuration**:

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (lr=1e-4, weight_decay=1e-5) |
| Scheduler | ReduceLROnPlateau (patience=5, factor=0.5) |
| Batch size | 4 |
| Epochs | 50 (early stopping patience=15) |
| Mixed precision | AMP (FP16) on CUDA |
| Gradient clipping | max_norm=5.0 |
    """)

    st.divider()

    st.subheader("6. Hazard Assessment - Logistic Regression")
    st.markdown("""
**Model**: sklearn Pipeline (StandardScaler + OneHotEncoder + LogisticRegression)

**Input**: 23 tabular features per lake

**Output**: Hazard probability P(GLOF) in [0, 1]

**Classification thresholds**:
- **Low risk**: P < 0.33
- **Medium risk**: 0.33 <= P < 0.66
- **High risk**: P >= 0.66

**Volume estimation** (Huggel et al., 2002): V = 0.0435 * A^1.29

**Dam breach** (Froehlich, 2008): Q_peak = 0.607 * V^0.295 * Hw^1.24
    """)

    st.divider()

    st.subheader("7. Flood Routing & Exposure Analysis")
    st.markdown("""
**Method**: Simplified kinematic wave routing along drainage network

1. **Drainage path**: Lake to nearest river segment to downstream to basin outlet
2. **Wave speed**: Empirical 5-15 m/s based on channel slope
3. **Inundation corridor**: Buffer around drainage path proportional to discharge
4. **Exposure**: Settlements, roads, and population within flood corridor

**Cross-section model**: Trapezoidal channel with floodplain (20-40 m main, 100-400 m floodplain)
    """)

    st.subheader("8. Top Risk Lakes - Summary")
    top10 = lakes.nlargest(10, "hazard_prob")[["lake_id", "Latitude", "Longitude", "lake_area_ha", "elevation_m", "hazard_prob", "hazard_class"]].copy()
    top10.columns = ["Lake ID", "Lat (N)", "Lon (E)", "Area (ha)", "Elevation (m)", "Hazard Prob", "Risk Class"]
    st.dataframe(top10, use_container_width=True, hide_index=True)
