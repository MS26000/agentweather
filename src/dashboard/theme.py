"""Weather theme selection and animated Streamlit CSS."""
import pandas as pd


MODES = ("clear", "rain", "storm", "hot", "night")


def dynamic_mode(frame):
    """Choose a visual mode from the latest forecast."""
    values = frame.set_index("metric")["forecast"].astype(float).to_dict()
    rain = values.get("rain_prob", 0)
    precip = values.get("precip_mm", 0)
    wind = values.get("wind_kmh", 0)
    temp = values.get("temp_c", 20)
    target = pd.to_datetime(frame["target_time"].iloc[0], utc=True)
    hour = target.tz_convert("Asia/Karachi").hour

    if rain >= 0.8 and wind >= 30:
        return "storm"
    if rain >= 0.5 or precip >= 1:
        return "rain"
    if temp >= 35:
        return "hot"
    if hour < 6 or hour >= 18:
        return "night"
    return "clear"


def theme_css(mode, motion=True):
    """Return an animated weather background and polished dashboard styling."""
    motion_css = "" if motion else """
      .weather-backdrop *, .weather-backdrop *::before,
      .weather-backdrop *::after { animation-play-state: paused !important; }
    """
    return f"""
    <style>
      :root {{
        --weather-accent: #168AAD;
        --weather-glass: rgba(255, 255, 255, .78);
        --weather-text: #123042;
      }}
      [data-testid="stAppViewContainer"] {{
        background: transparent;
        color: var(--weather-text);
      }}
      [data-testid="stHeader"] {{ background: transparent; }}
      .weather-title {{
        position: relative;
        z-index: 3;
        margin: 0 0 1.15rem;
        padding: 1.15rem 1.35rem;
        border-radius: 22px;
        background: rgba(255, 255, 255, .88);
        border: 1px solid rgba(255, 255, 255, .95);
        box-shadow: 0 14px 34px rgba(20, 66, 84, .14);
        backdrop-filter: blur(18px);
      }}
      .weather-title h1 {{
        margin: 0;
        color: #123042 !important;
        font-size: 2.55rem;
        line-height: 1.1;
        font-weight: 760;
      }}
      .weather-title p {{
        margin: .35rem 0 0;
        color: #315568 !important;
        font-size: 1.05rem;
        font-weight: 520;
      }}
      .icon-heading {{
        display:flex; align-items:center; gap:.8rem;
        margin:.55rem 0 .9rem; padding:.75rem 1rem;
        border-radius:18px;
        background:rgba(255,255,255,.76);
        border:1px solid rgba(255,255,255,.86);
        box-shadow:0 8px 24px rgba(20,66,84,.08);
        backdrop-filter:blur(14px);
      }}
      .icon-heading-icon {{
        display:grid; place-items:center; width:42px; height:42px;
        border-radius:14px; flex:0 0 42px;
        background:linear-gradient(135deg,#168AAD,#64b5d1);
        color:#fff; font-size:1.25rem; font-weight:800;
        box-shadow:0 8px 18px rgba(22,138,173,.24);
      }}
      .icon-heading h2 {{
        margin:0; color:#123042; font-size:1.35rem;
      }}
      .icon-heading p {{
        margin:.18rem 0 0; color:#315568; font-size:.92rem;
      }}
      .app-footer {{
        margin-top: 2.2rem;
        padding: 1rem 1.2rem;
        border-radius: 18px;
        background: rgba(255, 255, 255, .72);
        border: 1px solid rgba(255, 255, 255, .82);
        box-shadow: 0 10px 28px rgba(20, 66, 84, .10);
        backdrop-filter: blur(16px);
        color: #315568;
        text-align: center;
      }}
      .app-footer strong {{
        display: block;
        margin-bottom: .35rem;
        color: #123042;
      }}
      .app-footer .profile-links {{
        display:flex;
        justify-content:center;
        flex-wrap:wrap;
        gap:.55rem;
        margin-top:.35rem;
      }}
      .app-footer a {{
        display:inline-flex;
        align-items:center;
        gap:.42rem;
        padding:.45rem .72rem;
        border-radius:999px;
        background:rgba(235,248,252,.88);
        border:1px solid rgba(22,138,173,.22);
        color: #07506a;
        font-weight: 650;
        text-decoration: none;
      }}
      .app-footer a:hover {{
        background:#168AAD;
        color:#fff;
        text-decoration:none;
        transform:translateY(-1px);
      }}
      .app-footer svg {{
        width:1.1rem;
        height:1.1rem;
        fill:currentColor;
        flex:0 0 auto;
      }}
      [data-testid="stMainBlockContainer"] {{
        max-width: 1180px;
        padding-top: 2.2rem;
        padding-bottom: 4rem;
        position: relative;
        z-index: 1;
      }}
      [data-testid="stSidebar"] {{
        background: rgba(238, 250, 255, .82);
        backdrop-filter: blur(18px);
        border-right: 1px solid rgba(255, 255, 255, .5);
        z-index: 2;
      }}
      [data-testid="stButtonGroup"] {{
        position: relative;
        z-index: 4;
        background: rgba(255, 255, 255, .94);
        border: 1px solid rgba(255, 255, 255, .95);
        border-radius: 18px;
        padding: .45rem;
        box-shadow: 0 10px 30px rgba(20, 66, 84, .16);
        backdrop-filter: blur(18px);
      }}
      [data-testid="stButtonGroup"] [role="radiogroup"] {{
        gap: .45rem;
      }}
      [data-testid="stButtonGroup"] button[data-variant="pills"] {{
        background: rgba(235, 248, 252, .92) !important;
        color: #123042 !important;
        border: 1px solid rgba(22, 138, 173, .25) !important;
        border-radius: 12px !important;
        font-weight: 650 !important;
        opacity: 1 !important;
      }}
      [data-testid="stButtonGroup"] button[data-variant="pills"][aria-checked="true"] {{
        background: #168AAD !important;
        color: #ffffff !important;
        border-color: #168AAD !important;
        box-shadow: 0 5px 16px rgba(22, 138, 173, .34);
      }}
      [data-testid="stDataFrame"], [data-testid="stMetric"] {{
        background: var(--weather-glass);
        border: 1px solid rgba(255, 255, 255, .7);
        border-radius: 18px;
        box-shadow: 0 14px 36px rgba(30, 86, 110, .12);
        backdrop-filter: blur(16px);
      }}
      [data-testid="stMetric"] {{ padding: 1rem; }}
      .weather-backdrop {{
        position: fixed; inset: 0; z-index: 0; pointer-events: none;
        overflow: hidden; background: linear-gradient(135deg, #dff7ff, #9bcbe9);
      }}
      .weather-backdrop.clear {{ background: linear-gradient(135deg, #bdefff, #8bd0f1, #fff4c2); }}
      .weather-backdrop.rain {{ background: linear-gradient(135deg, #58738c, #89aab8, #cbd9df); }}
      .weather-backdrop.storm {{ background: linear-gradient(135deg, #25313d, #3d5366, #788995); }}
      .weather-backdrop.hot {{ background: linear-gradient(135deg, #ffcf88, #f07b55, #f9d2a5); }}
      .weather-backdrop.night {{ background: linear-gradient(135deg, #0b1740, #1c3d61, #4a6680); }}
      .weather-backdrop .sun {{
        position: absolute; width: 160px; height: 160px; border-radius: 50%;
        right: 12%; top: 10%; background: #ffe89a;
        box-shadow: 0 0 70px rgba(255, 222, 112, .9);
        animation: sunPulse 5s ease-in-out infinite;
      }}
      .weather-backdrop.rain .sun, .weather-backdrop.storm .sun,
      .weather-backdrop.night .sun {{ opacity: 0; }}
      .weather-backdrop .cloud {{
        position: absolute; width: 180px; height: 55px; border-radius: 50px;
        background: rgba(255,255,255,.82); filter: blur(.2px);
        animation: cloudDrift 24s linear infinite;
      }}
      .weather-backdrop .cloud::before, .weather-backdrop .cloud::after {{
        content: ""; position: absolute; border-radius: 50%;
        background: inherit;
      }}
      .weather-backdrop .cloud::before {{ width: 78px; height: 78px; left: 28px; bottom: 15px; }}
      .weather-backdrop .cloud::after {{ width: 96px; height: 96px; right: 22px; bottom: 10px; }}
      .weather-backdrop .cloud-a {{ left: -220px; top: 18%; }}
      .weather-backdrop .cloud-b {{ left: -300px; top: 48%; animation-duration: 31s; animation-delay: -9s; }}
      .weather-backdrop.rain .cloud, .weather-backdrop.storm .cloud {{
        background: rgba(203, 216, 224, .78);
      }}
      .weather-backdrop .rain-layer {{
        position: absolute; inset: -40%; opacity: 0;
        background: repeating-linear-gradient(108deg, transparent 0 26px,
          rgba(207, 236, 255, .55) 26px 28px);
        animation: rainFall 1.1s linear infinite;
      }}
      .weather-backdrop.rain .rain-layer,
      .weather-backdrop.storm .rain-layer {{ opacity: .65; }}
      .weather-backdrop .lightning {{
        position:absolute; inset:0; opacity:0; background:#fff;
        animation: lightning 7s linear infinite;
      }}
      .weather-backdrop.storm .lightning {{ opacity: .08; }}
      .weather-backdrop .stars {{
        position:absolute; inset:0; opacity:0;
        background-image: radial-gradient(#fff 1px, transparent 1px);
        background-size: 68px 68px;
        animation: starsTwinkle 4s ease-in-out infinite;
      }}
      .weather-backdrop.night .stars {{ opacity: .55; }}
      .weather-hero {{
        position: relative; overflow: hidden; border-radius: 24px;
        padding: 1.35rem 1.6rem; margin-bottom: 1rem;
        color: #123042; background: rgba(255,255,255,.72);
        border: 1px solid rgba(255,255,255,.72);
        box-shadow: 0 18px 50px rgba(35, 91, 115, .16);
        backdrop-filter: blur(18px);
      }}
      .weather-hero strong {{ font-size: 1.35rem; }}
      .weather-hero .weather-icon {{
        float:right; font-size: 3.8rem; animation: iconFloat 3.5s ease-in-out infinite;
      }}
      .alert-banner {{
        display:flex; align-items:center; gap:.8rem; margin:.7rem 0 1rem;
        padding:.85rem 1.1rem; border-radius:16px;
        background: rgba(255,255,255,.88); color:#123042;
        border-left: 5px solid #168AAD;
        box-shadow: 0 10px 28px rgba(20,66,84,.12);
        backdrop-filter: blur(16px);
      }}
      .alert-banner strong {{
        padding:.25rem .55rem; border-radius:999px;
        background:#168AAD; color:#fff;
      }}
      .alert-banner.level-2 {{ border-left-color:#f2a900; }}
      .alert-banner.level-2 strong {{ background:#f2a900; color:#3d2c00; }}
      .alert-banner.level-3 {{ border-left-color:#d64045; }}
      .alert-banner.level-3 strong {{ background:#d64045; }}
      .weather-report-card {{
        margin:.6rem 0 1.2rem; padding:1.35rem 1.5rem;
        border-radius:22px; background:rgba(255,255,255,.82);
        border:1px solid rgba(255,255,255,.92);
        box-shadow:0 16px 42px rgba(20,66,84,.14);
        backdrop-filter:blur(18px); color:#123042;
      }}
      .weather-report-card h3 {{
        margin:0 0 .65rem; font-size:1.55rem; color:#123042;
      }}
      .weather-report-card p {{ line-height:1.65; margin:0 0 .8rem; }}
      .weather-report-card small {{ color:#315568; }}
      @keyframes sunPulse {{ 50% {{ transform: scale(1.08); }} }}
      @keyframes cloudDrift {{ to {{ transform: translateX(calc(100vw + 420px)); }} }}
      @keyframes rainFall {{ to {{ transform: translateY(110px); }} }}
      @keyframes lightning {{ 0%, 96%, 100% {{ opacity:0; }} 97% {{ opacity:.55; }} }}
      @keyframes starsTwinkle {{ 50% {{ opacity:.25; }} }}
      @keyframes iconFloat {{ 50% {{ transform: translateY(-8px) rotate(2deg); }} }}
      @media (prefers-reduced-motion: reduce) {{
        .weather-backdrop *, .weather-backdrop *::before,
        .weather-backdrop *::after {{ animation: none !important; }}
      }}
      @media (max-width: 760px) {{
        [data-testid="stMainBlockContainer"] {{ padding: 1rem .75rem 3rem; }}
        .weather-title {{ padding: 1rem; border-radius: 18px; }}
        .weather-title h1 {{ font-size: 2rem; }}
        .weather-title p {{ font-size: .95rem; }}
        [data-testid="stButtonGroup"] {{ padding: .35rem; }}
        [data-testid="stButtonGroup"] [role="radiogroup"] {{
          flex-wrap: wrap;
          gap: .35rem;
        }}
        [data-testid="stButtonGroup"] button[data-variant="pills"] {{
          flex: 1 1 auto;
          min-width: 7rem;
          padding: .45rem .65rem !important;
        }}
        .weather-hero {{ padding: 1rem; border-radius: 18px; }}
        .weather-hero .weather-icon {{ font-size: 2.8rem; }}
        .app-footer {{ padding: .85rem; }}
        [data-testid="stMetric"] {{ min-width: 0; }}
      }}
      {motion_css}
    </style>
    <div class="weather-backdrop {mode}">
      <div class="stars"></div><div class="sun"></div>
      <div class="cloud cloud-a"></div><div class="cloud cloud-b"></div>
      <div class="rain-layer"></div><div class="lightning"></div>
    </div>
    """
