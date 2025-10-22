import pandas as pd
import plotly.express as px

# Load the data from a CSV file
df_base = pd.read_csv(
    "/home/admpdi/Projects/edgeAI/LIC_compute_efficiency/E2E_inference/rd_results_jxl_final.csv"
)

df_codecs = pd.read_json(
    "/home/admpdi/Projects/edgeAI/LIC_compute_efficiency/E2E_inference/backup/512x1024_LIC360_WS_measurements-final.json"
)


# Calculate the average bpp and ws-psnr per quality
df_agg = (
    df_base.groupby("distance")
    .agg({"bpp": "mean", "ws-psnr": "mean", "ws-ssim": "mean"})
    .reset_index()
)

jpeg_xl_series = pd.Series(
    {
        "name": "JPEG-XL",
        "bpp": df_agg["bpp"].tolist(),
        "ws-psnr": df_agg["ws-psnr"].tolist(),
        "ws-ssim": df_agg["ws-ssim"].tolist(),
    }
)

# Add the new series as a new column named 'JPEG-XL' to df_codecs
# df_codecs["JPEG-XL"] = jpeg_xl_series

df_long = df_codecs.T
df_long = df_long.explode(["bpp", "ws-psnr", "ws-ssim"]).reset_index(drop=True)
# Ensure data types are numeric for plotting
df_long["bpp"] = pd.to_numeric(df_long["bpp"])
df_long["ws-psnr"] = pd.to_numeric(df_long["ws-psnr"])
df_long["ws-ssim"] = pd.to_numeric(df_long["ws-ssim"])

# --- COMMON SETTINGS ---
title_font = dict(size=40, family="Times")  # slightly smaller title font
axis_font = dict(size=40, family="Times")  # smaller axis & tick font
legend_font = dict(size=26, family="Times")  # smaller axis & tick font

line_width = 3  # thicker lines for better visibility
marker_size = 10  # slightly larger markers

H, W = 480, 640  # size before scaling

# ======================
# WS-PSNR PLOT
# ======================
fig = px.line(
    df_long,
    x="bpp",
    y="ws-psnr",
    color="name",
    symbol="name",
    line_dash="name",
    title="",
    template="plotly_white",
    markers=True,
    render_mode="svg",
    color_discrete_sequence=px.colors.qualitative.G10,
)

# Adjust line thickness & marker size
fig.update_traces(line=dict(width=line_width), marker=dict(size=marker_size))

# Layout & fonts
fig.update_layout(
    legend_title_text="",
    title_font=title_font,
    margin=dict(l=30, r=30, t=40, b=30),
    xaxis=dict(
        title="bpp",
        title_font=axis_font,
        tickfont=axis_font,
        showgrid=True,
        gridwidth=1,
        gridcolor="LightGray",
        range=[0, 2.3],
        mirror=True,  # ensures axes are mirrored when we add a frame
    ),
    yaxis=dict(
        title="WS-PSNR (dB)",
        title_font=axis_font,
        tickfont=axis_font,
        showgrid=True,
        gridwidth=1,
        gridcolor="LightGray",
        range=[24, 44],
        mirror=True,
    ),
    legend=dict(
        orientation="v",  # vertical legend
        x=0.98,  # near right edge
        y=0.02,  # near bottom edge
        xanchor="right",
        yanchor="bottom",
        bgcolor="rgba(255,255,255,0.6)",  # semi-transparent white background
        bordercolor="black",
        borderwidth=1,
        font=legend_font,
    ),
    plot_bgcolor="white",
)

# Add thick frame around the figure
fig.update_xaxes(showline=True, linewidth=2, linecolor="black")
fig.update_yaxes(showline=True, linewidth=2, linecolor="black")

fig.write_image("all.png", scale=5, width=W, height=H)


# ======================
# WS-SSIM PLOT
# ======================
df_long_ssim = df_long.loc[
    (df_long["name"] != "Bidgoli et al. [14]")
    & (df_long["name"] != "Wawerek-López et al. [19]")
]

fig2 = px.line(
    df_long_ssim,
    x="bpp",
    y="ws-ssim",
    color="name",
    symbol="name",
    line_dash="name",
    title="",
    template="plotly_white",
    markers=True,
    render_mode="svg",
    color_discrete_sequence=px.colors.qualitative.G10,
)

fig2.update_traces(line=dict(width=line_width), marker=dict(size=marker_size))

fig2.update_layout(
    legend_title_text="",
    title_font=title_font,
    margin=dict(l=30, r=30, t=40, b=30),
    xaxis=dict(
        title="bpp",
        title_font=axis_font,
        tickfont=axis_font,
        showgrid=True,
        gridwidth=1,
        gridcolor="LightGray",
        range=[0, 0.6],
        mirror=True,
    ),
    yaxis=dict(
        title="WS-SSIM",
        title_font=axis_font,
        tickfont=axis_font,
        showgrid=True,
        gridwidth=1,
        gridcolor="LightGray",
        range=[0.8, 1],
        mirror=True,
    ),
    legend=dict(
        orientation="v",
        x=0.98,
        y=0.02,
        xanchor="right",
        yanchor="bottom",
        bgcolor="rgba(255,255,255,0.6)",
        bordercolor="black",
        borderwidth=1,
        font=legend_font,
    ),
    plot_bgcolor="white",
)

fig2.update_xaxes(showline=True, linewidth=2, linecolor="black")
fig2.update_yaxes(showline=True, linewidth=2, linecolor="black")

fig2.write_image("all_ssim.png", scale=5, width=W, height=H)
