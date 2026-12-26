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
      [data-testid="stTab"] {{
        background: rgba(255, 255, 255, .88);
        border: 1px solid rgba(255, 255, 255, .9);
        border-radius: 14px 14px 0 0;
        padding: .65rem 1.1rem;
        color: #123042 !important;
        box-shadow: 0 8px 24px rgba(20, 66, 84, .10);
        backdrop-filter: blur(18px);
      }}
      [data-testid="stTab"][aria-selected="true"] {{
        background: rgba(255, 255, 255, .98);
        color: #07506a !important;
        border-bottom: 3px solid #168AAD;
      }}
      [data-testid="stTab"][aria-selected="false"] {{
        opacity: .82;
      }}
      [data-testid="stTab"] p,
      [data-testid="stTab"] span {{
        color: #123042 !important;
      }}
      [data-testid="stTab"][aria-selected="true"] p,
      [data-testid="stTab"][aria-selected="true"] span {{
        color: #07506a !important;
        font-weight: 700;
      }}
      [data-testid="stTabs"] {{
        background: rgba(255, 255, 255, .28);
        border-radius: 18px;
        padding: .25rem;
        backdrop-filter: blur(14px);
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
      {motion_css}
    </style>
    <div class="weather-backdrop {mode}">
      <div class="stars"></div><div class="sun"></div>
      <div class="cloud cloud-a"></div><div class="cloud cloud-b"></div>
      <div class="rain-layer"></div><div class="lightning"></div>
    </div>
    """
