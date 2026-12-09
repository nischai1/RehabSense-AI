from __future__ import annotations
import os, re, time, json, sqlite3, threading, queue
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
SESSION_DIR = DATA_DIR / "sessions"
DB_PATH = DATA_DIR / "rehabsense.sqlite3"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SESSION_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="RehabSense AI | Recovery Intelligence", page_icon="🩺", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root { --ink:#102a43; --muted:#627d98; --line:#d9e2ec; --bg:#f4f7fb; --blue:#2367e8; }
.stApp { background:var(--bg); }
.block-container { padding-top:1.35rem; max-width:1500px; }
h1,h2,h3 { color:var(--ink); letter-spacing:-.02em; }
.hero { background:linear-gradient(120deg,#102a43,#1e4e8c); color:white; padding:25px 28px; border-radius:18px; margin-bottom:18px; }
.hero h1 { color:white; margin:0; font-size:2rem; }
.hero p { color:#d9eafd; margin:.45rem 0 0 0; }
.panel { background:white; border:1px solid var(--line); border-radius:15px; padding:16px 18px; }
.small-muted { color:var(--muted); font-size:.88rem; }
div[data-testid="stMetric"] { background:white; border:1px solid var(--line); padding:12px 15px; border-radius:13px; }
.stButton>button { border-radius:10px; font-weight:650; min-height:2.6rem; }
[data-testid="stSidebar"] { background:#edf3fa; }
</style>
""", unsafe_allow_html=True)

# ---- persistence ----
def db():
    """Open the local SQLite database and safely migrate older schemas."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=15, check_same_thread=False)
    con.execute("PRAGMA busy_timeout=15000")
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("""CREATE TABLE IF NOT EXISTS sessions(
        id TEXT PRIMARY KEY, patient TEXT, exercise TEXT, started_at TEXT, duration_s REAL,
        sample_rate_hz REAL, n_samples INTEGER, quality_status TEXT, label TEXT,
        mean_rms REAL, mean_mav REAL, peak_to_peak REAL, repetition_count INTEGER,
        summary TEXT, csv_path TEXT, source TEXT)""")
    # Add any missing columns to databases created by earlier app versions.
    existing = {row[1] for row in con.execute("PRAGMA table_info(sessions)").fetchall()}
    migrations = {
        "patient": "TEXT", "exercise": "TEXT", "started_at": "TEXT",
        "duration_s": "REAL", "sample_rate_hz": "REAL", "n_samples": "INTEGER",
        "quality_status": "TEXT", "label": "TEXT", "mean_rms": "REAL",
        "mean_mav": "REAL", "peak_to_peak": "REAL", "repetition_count": "INTEGER",
        "summary": "TEXT", "csv_path": "TEXT", "source": "TEXT"
    }
    for col, typ in migrations.items():
        if col not in existing:
            con.execute(f"ALTER TABLE sessions ADD COLUMN {col} {typ}")
    con.commit()
    return con


def save_session(df, patient, exercise, started, source, label="UNVERIFIED", summary=""):
    """Persist CSV first, then metadata; verify the CSV and clean up on DB failure."""
    if df is None or df.empty:
        raise ValueError("Cannot save an empty recording: no parsed samples were captured.")
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    sid = datetime.now().strftime("RS-%Y%m%d-%H%M%S-%f")
    path = SESSION_DIR / f"{sid}.csv"
    # Make a durable CSV and verify it before inserting metadata.
    df.to_csv(path, index=False, encoding="utf-8")
    if not path.is_file() or path.stat().st_size == 0:
        raise OSError(f"CSV save verification failed. Expected file: {path}")

    tcol = next((c for c in ["timestamp_s", "time_s", "elapsed_s"] if c in df.columns), None)
    if tcol and len(df) > 1:
        t = pd.to_numeric(df[tcol], errors="coerce").dropna()
        duration = float(t.max() - t.min()) if len(t) > 1 else 0.0
    else:
        duration = 0.0
    fs = (len(df) - 1) / duration if duration > 0 else 0.0
    x = signal_column(df)
    vals = pd.to_numeric(df[x], errors="coerce").dropna().to_numpy() if x else np.array([])
    if len(vals):
        centered = vals - np.median(vals)
        rms = float(np.sqrt(np.mean(centered ** 2)))
        mav = float(np.mean(np.abs(centered)))
        p2p = float(np.percentile(vals, 99) - np.percentile(vals, 1))
    else:
        rms = mav = p2p = float("nan")
    status, notes = quality_check(df, fs)
    if summary:
        notes = f"{summary} {notes}".strip()

    con = None
    try:
        con = db()
        con.execute("""INSERT INTO sessions
            (id, patient, exercise, started_at, duration_s, sample_rate_hz, n_samples,
             quality_status, label, mean_rms, mean_mav, peak_to_peak, repetition_count,
             summary, csv_path, source)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (sid, patient, exercise, started, duration, fs, len(df), status, label,
             rms, mav, p2p, None, notes, str(path.resolve()), source))
        con.commit()
    except Exception:
        # Do not silently leave an orphan CSV that the dashboard cannot find.
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass
        raise
    finally:
        if con is not None:
            con.close()
    return sid, path.resolve(), status, notes


def load_sessions(patient):
    con = db()
    try:
        df = pd.read_sql_query(
            "SELECT * FROM sessions WHERE patient=? ORDER BY started_at",
            con, params=(patient,))
    finally:
        con.close()
    # Recover gracefully if files were moved, while keeping the missing path visible.
    if not df.empty and "csv_path" in df:
        df["csv_exists"] = df["csv_path"].map(lambda p: bool(p) and Path(p).is_file())
    return df


def find_session_csvs():
    """List CSV files physically present in the app's session directory."""
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(SESSION_DIR.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)

def signal_column(df):
    candidates=["raw_adc","adc","raw","emg","value","sample","smoothed_adc"]
    for c in candidates:
        if c in df.columns: return c
    numeric=[c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in ["timestamp_us","timestamp","device_elapsed_us","elapsed_ms","time_ms","timestamp_s","time_s","elapsed_s"]]
    return numeric[0] if numeric else None

def normalize_input_frame(df):
    df=df.copy()
    df.columns=[str(c).strip().lower().replace(" ","_") for c in df.columns]
    aliases={"device_elapsed_us":"timestamp_us","elapsed_us":"timestamp_us","time_us":"timestamp_us",
             "timestamp":"timestamp_us","timestamp_ms":"time_ms","elapsed_ms":"time_ms",
             "raw":"raw_adc","raw_count":"raw_adc","adc_raw":"raw_adc","smoothed":"smoothed_adc",
             "smooth_adc":"smoothed_adc","calculated_mv":"voltage_mv","a0_voltage_mv":"voltage_mv"}
    df=df.rename(columns={c:aliases[c] for c in df.columns if c in aliases})
    # Convert device timestamps to elapsed seconds, keeping the original column.
    if "timestamp_us" in df:
        ts = pd.to_numeric(df["timestamp_us"], errors="coerce")
        valid = ts.dropna()
        df["timestamp_s"] = (ts - valid.iloc[0]) / 1e6 if len(valid) else np.nan
    elif "time_ms" in df:
        ts = pd.to_numeric(df["time_ms"], errors="coerce")
        valid = ts.dropna()
        df["timestamp_s"] = (ts - valid.iloc[0]) / 1000.0 if len(valid) else np.nan
    elif "timestamp_s" not in df:
        df["timestamp_s"] = np.arange(len(df), dtype=float) / 550.0
    for c in df.columns:
        if c not in ["label", "exercise", "patient", "session_id"]:
            try:
                df[c] = pd.to_numeric(df[c], errors="raise")
            except (ValueError, TypeError):
                pass
    return df

def quality_check(df, fs):
    issues=[]
    if len(df)<100: issues.append("Very few samples; inspect the serial stream.")
    if not np.isfinite(fs) or fs<100: issues.append("Observed sample rate is below 100 Hz or unavailable.")
    if fs>1000: issues.append("Unexpectedly high observed sample rate; verify timestamp units.")
    x=signal_column(df)
    if x:
        v=pd.to_numeric(df[x],errors="coerce").dropna().to_numpy()
        if len(v):
            if np.mean(np.isclose(v,-31869))>0.005: issues.append("Repeated -31869 readings detected; verify ADC/configuration or firmware sentinel behavior.")
            if np.mean(np.isclose(v,32767)|np.isclose(v,-32768))>0.005: issues.append("ADC rail-like values detected.")
            if np.nanstd(v)<1: issues.append("Nearly constant signal; check electrodes, wiring, and acquisition.")
            if np.mean(~np.isfinite(pd.to_numeric(df[x],errors="coerce")))>0.01: issues.append("Missing or non-numeric signal values.")
    if issues: return "REVIEW REQUIRED", " ".join(issues)
    return "PILOT — REVIEW", "Basic automated checks passed; this is not clinical validation."

def features_for_windows(df, window_s=1.0):
    xcol=signal_column(df)
    if not xcol: return pd.DataFrame()
    y=pd.to_numeric(df[xcol],errors="coerce")
    t=pd.to_numeric(df["timestamp_s"],errors="coerce")
    tmp=pd.DataFrame({"t":t,"x":y}).dropna()
    if tmp.empty: return pd.DataFrame()
    tmp["window"]=np.floor((tmp["t"]-tmp["t"].min())/window_s).astype(int)
    rows=[]
    for w,g in tmp.groupby("window"):
        x=g.x.to_numpy(dtype=float)
        if not len(x): continue
        ac=x-np.median(x)
        rows.append({"time_s":float(g.t.median()-tmp.t.min()),"RMS_counts":float(np.sqrt(np.mean(ac**2))),
                     "MAV_counts":float(np.mean(np.abs(ac))),"peak_to_peak_counts":float(np.percentile(x,99)-np.percentile(x,1)),
                     "zero_crossings":int(np.sum((ac[:-1]*ac[1:]<0)))})
    return pd.DataFrame(rows)

def report_text(df, exercise, fs, status, notes):
    xcol=signal_column(df)
    if not xcol: return "Signal column was not identified. Inspect the CSV schema."
    x=pd.to_numeric(df[xcol],errors="coerce").dropna().to_numpy()
    if len(x)<10: return "Too few valid samples to summarize this session."
    ac=x-np.median(x); rms=float(np.sqrt(np.mean(ac**2))); mav=float(np.mean(np.abs(ac)))
    duration=(len(x)-1)/fs if fs>0 else 0
    feats=features_for_windows(df,1.0)
    if len(feats)>2:
        first=float(feats.RMS_counts.iloc[:max(1,len(feats)//3)].median())
        last=float(feats.RMS_counts.iloc[-max(1,len(feats)//3):].median())
        change=((last-first)/first*100) if first>0 else np.nan
    else: change=np.nan
    lines=[f"**Exercise:** {exercise}",f"**Captured duration:** approximately {duration:.1f} seconds",
           f"**Observed sampling rate:** {fs:.1f} Hz" if fs>0 else "**Observed sampling rate:** unavailable",
           f"**Median-centred RMS:** {rms:.2f} ADC counts",f"**MAV:** {mav:.2f} ADC counts",
           f"**Acquisition review:** {status}",notes]
    if np.isfinite(change):
        lines.append(f"RMS activity in the final third was {change:+.1f}% versus the first third. This describes signal amplitude variation only; it is not a validated fatigue or recovery score.")
    lines.append("This report is a technical session summary, not a diagnosis. EMG amplitude alone cannot confirm correct movement, muscle force, or recovery.")
    return "\n\n".join(lines)

def parse_serial_line(line, origin_s, n):
    line = line.strip()
    if not line or line.startswith(("#", "//")):
        return None
    # Accept comma/semicolon/tab/space-separated numeric rows; ignore CSV headers and banners.
    parts = re.split(r"[,;\t ]+", line)
    try:
        nums = [float(p) for p in parts if p != ""]
    except ValueError:
        return None
    if not nums or not all(np.isfinite(v) for v in nums):
        return None
    if len(nums) == 1:
        return {"timestamp_s": n / 550.0, "raw_adc": nums[0]}
    # Expected firmware format: device_elapsed_us,raw_adc[,smoothed_adc[,voltage_mv]]
    row = {"timestamp_us": nums[0], "raw_adc": nums[1]}
    if len(nums) >= 3:
        row["smoothed_adc"] = nums[2]
    if len(nums) >= 4:
        row["voltage_mv"] = nums[3]
    return row


def online_signal_model(rows, window_size=250):
    """Transparent online signal-state estimator; not a trained clinical classifier."""
    if not rows:
        return {"state": "Waiting for samples", "rms": np.nan, "mav": np.nan, "confidence": "—"}
    frame = pd.DataFrame(rows[-window_size:])
    col = signal_column(frame)
    if not col:
        return {"state": "Signal unavailable", "rms": np.nan, "mav": np.nan, "confidence": "—"}
    x = pd.to_numeric(frame[col], errors="coerce").dropna().to_numpy(dtype=float)
    if len(x) < 20:
        return {"state": "Collecting baseline", "rms": np.nan, "mav": np.nan, "confidence": "Low"}
    centered = x - np.median(x)
    rms = float(np.sqrt(np.mean(centered ** 2)))
    mav = float(np.mean(np.abs(centered)))
    span = float(np.percentile(x, 99) - np.percentile(x, 1))
    rail_fraction = float(np.mean((x >= 32760) | (x <= -32760)))
    if rail_fraction > 0.01:
        state, confidence = "Check signal: rail-like values", "Rule-based flag"
    elif span < 2 or rms < 1:
        state, confidence = "Low variation / possible disconnected sensor", "Rule-based flag"
    else:
        # Relative activity marker only; without a calibrated rest baseline it is not a movement classifier.
        state, confidence = "Signal present — activity level not clinically classified", "Descriptive"
    return {"state": state, "rms": rms, "mav": mav, "confidence": confidence}


def mqtt_message_to_row(payload, elapsed_s, n):
    """Accept JSON messages or CSV-like payloads from ESP32 MQTT."""
    try:
        obj = json.loads(payload)
        if isinstance(obj, dict):
            row = {}
            ts = obj.get("timestamp_us", obj.get("device_elapsed_us", obj.get("timestamp")))
            raw = obj.get("raw_adc", obj.get("raw", obj.get("adc")))
            if raw is None:
                return None
            if ts is not None:
                row["timestamp_us"] = float(ts)
            else:
                row["timestamp_s"] = float(elapsed_s)
            row["raw_adc"] = float(raw)
            if obj.get("smoothed_adc") is not None:
                row["smoothed_adc"] = float(obj["smoothed_adc"])
            if obj.get("voltage_mv") is not None:
                row["voltage_mv"] = float(obj["voltage_mv"])
            if not all(np.isfinite(float(v)) for v in row.values()):
                return None
            return row
    except (ValueError, TypeError, json.JSONDecodeError):
        pass
    return parse_serial_line(payload, elapsed_s, n)

# ---- navigation and patient context ----
if "patient_name" not in st.session_state: st.session_state.patient_name="PILOT-001"
if "last_session_df" not in st.session_state: st.session_state.last_session_df=None
if "last_session_info" not in st.session_state: st.session_state.last_session_info=None

with st.sidebar:
    st.markdown("## 🩺 RehabSense AI")
    st.caption("Rehabilitation signal intelligence")
    patient=st.text_input("Patient / participant ID", value=st.session_state.patient_name)
    st.session_state.patient_name=patient.strip() or "PILOT-001"
    page=st.radio("Workspace",["Overview","Live recorder","Session analysis","Progress over time","Dataset & ML lab"])
    st.divider()
    st.caption("Prototype status: research use only")
    st.caption("Sensor input is not safety-certified. Do not use for diagnosis.")

st.markdown('<div class="hero"><h1>RehabSense AI</h1><p>Surface EMG session capture · signal-quality review · longitudinal rehabilitation tracking</p></div>',unsafe_allow_html=True)

if page=="Overview":
    sessions=load_sessions(st.session_state.patient_name)
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Saved sessions",len(sessions))
    c2.metric("Wrist curl sessions",int((sessions.exercise=="Wrist Curl").sum()) if len(sessions) else 0)
    c3.metric("Biceps curl sessions",int((sessions.exercise=="Biceps Curl").sum()) if len(sessions) else 0)
    c4.metric("Needs review",int(sessions.quality_status.eq("REVIEW REQUIRED").sum()) if len(sessions) else 0)
    st.subheader("Your rehabilitation session workspace")
    a,b=st.columns([1.3,1])
    with a:
        st.markdown('<div class="panel"><h3>Capture and compare</h3><p>Record a 60-second wrist curl or biceps curl from the ESP32-S3 serial stream. Review waveform activity, time-window features, acquisition quality, and session-to-session trends.</p></div>',unsafe_allow_html=True)
        st.info("Recommended workflow: verify the ADC input electrically → record a short test → review signal quality → record a full exercise session → compare only sessions collected under similar conditions.")
    with b:
        st.markdown('<div class="panel"><h3>What this system can report</h3><ul><li>Recorded samples and observed sampling rate</li><li>Median-centred RMS / MAV in ADC counts</li><li>Missing data, timestamp gaps, suspicious rail-like values</li><li>Changes in measured signal features across sessions</li></ul><p><b>Not currently clinically validated:</b> automatic form grading, muscle force, fatigue diagnosis, or percentage recovery.</p></div>',unsafe_allow_html=True)
    if len(sessions):
        st.subheader("Recent sessions")
        st.dataframe(sessions[["started_at","exercise","duration_s","sample_rate_hz","n_samples","quality_status","mean_rms","label"]].tail(8),width="stretch",hide_index=True)
    else: st.warning("No saved sessions for this participant yet. Open Live recorder to begin.")

elif page=="Live recorder":
    st.subheader("Live recorder")
    st.write("Stream from the ESP32-S3 over USB serial or Wi-Fi/MQTT. The online signal-state estimator runs while samples arrive; it is a transparent prototype check, not a trained clinical model.")
    left, right = st.columns([1, 1.3])
    with left:
        exercise = st.selectbox("Exercise", ["Wrist Curl", "Biceps Curl"])
        duration = st.number_input("Recording duration (seconds)", min_value=10, max_value=180, value=60, step=5)
        transport = st.radio("ESP32 connection", ["Wi-Fi / MQTT", "USB serial"], horizontal=True)
        if transport == "USB serial":
            port = st.text_input("Serial port", value="COM16", help="Windows: COM16. Raspberry Pi: /dev/ttyUSB0 or /dev/ttyACM0.")
            baud = st.selectbox("Baud rate", [460800, 230400, 115200, 921600], index=0)
        else:
            broker = st.text_input("MQTT broker hostname/IP", value="192.168.1.100")
            mqtt_port = st.number_input("MQTT port", min_value=1, max_value=65535, value=1883)
            topic = st.text_input("Topic", value="rehabsense/emg")
            mqtt_user = st.text_input("MQTT username (optional)", value="")
            mqtt_password = st.text_input("MQTT password (optional)", value="", type="password")
        expected_fs = st.number_input("Expected sample rate (Hz)", min_value=1, max_value=2000, value=550)
        st.caption("Use a broker reachable from the computer running Streamlit. The ESP32 and dashboard must use the same broker and topic.")
        start = st.button("● Start timed recording", type="primary", width="stretch")
    with right:
        st.markdown('<div class="panel"><h4>Before starting</h4><ol><li>Close Arduino Serial Monitor/Plotter when using USB serial.</li><li>For Wi-Fi, configure the ESP32 firmware with your Wi-Fi credentials, broker address and topic.</li><li>Firmware should publish JSON like <code>{"timestamp_us":123456,"raw_adc":1234,"smoothed_adc":1200}</code>.</li><li>Confirm the analog front end and human-connected circuit are electrically safe before attaching electrodes.</li></ol></div>', unsafe_allow_html=True)
    status_box = st.empty()
    plot_box = st.empty()
    metric_box = st.empty()
    model_box = st.empty()
    if start:
        rows = []
        bad = 0
        start_wall = datetime.now().astimezone().isoformat(timespec="seconds")
        t0 = time.monotonic()
        last_draw = 0
        mqtt_client = None
        mqtt_queue = queue.Queue(maxsize=20000)
        source_name = "ESP32-S3 USB serial"
        try:
            if transport == "USB serial":
                try:
                    import serial
                except ImportError:
                    st.error("pyserial is missing. Run: python -m pip install pyserial")
                    st.stop()
                connection = serial.Serial(port, baud, timeout=0.15)
                time.sleep(0.25)
                connection.reset_input_buffer()
                status_box.info(f"Connected to {port} at {baud} baud. Recording for {duration} seconds…")
                source_name = f"ESP32-S3 USB serial ({port})"
            else:
                try:
                    import paho.mqtt.client as mqtt
                except ImportError:
                    st.error("MQTT support is missing. Run: python -m pip install paho-mqtt")
                    st.stop()
                if not broker.strip():
                    st.error("Enter the MQTT broker hostname or IP address.")
                    st.stop()
                source_name = f"ESP32-S3 Wi-Fi MQTT ({broker}:{mqtt_port}, {topic})"
                def on_connect(client, userdata, flags, reason_code, properties=None):
                    if int(getattr(reason_code, "value", reason_code)) == 0:
                        client.subscribe(topic.strip(), qos=0)
                def on_message(client, userdata, msg):
                    try:
                        mqtt_queue.put_nowait(msg.payload.decode("utf-8", errors="ignore").strip())
                    except queue.Full:
                        pass
                try:
                    mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"rehabsense-{int(time.time())}")
                except (AttributeError, TypeError):
                    mqtt_client = mqtt.Client(client_id=f"rehabsense-{int(time.time())}")
                if mqtt_user.strip():
                    mqtt_client.username_pw_set(mqtt_user.strip(), mqtt_password)
                mqtt_client.on_connect = on_connect
                mqtt_client.on_message = on_message
                mqtt_client.connect(broker.strip(), int(mqtt_port), keepalive=30)
                mqtt_client.loop_start()
                status_box.info(f"Connecting to MQTT broker {broker}:{mqtt_port}; topic `{topic}`. Recording for {duration} seconds…")
                time.sleep(0.5)

            try:
                while time.monotonic() - t0 < duration:
                    elapsed = time.monotonic() - t0
                    line = ""
                    if transport == "USB serial":
                        line = connection.readline().decode("utf-8", errors="ignore").strip()
                    else:
                        try:
                            line = mqtt_queue.get(timeout=0.1)
                        except queue.Empty:
                            line = ""
                    if line:
                        row = mqtt_message_to_row(line, elapsed, len(rows)) if transport != "USB serial" else parse_serial_line(line, elapsed, len(rows))
                        if row is None:
                            bad += 1
                        else:
                            row["pc_elapsed_s"] = elapsed
                            rows.append(row)
                    now = time.monotonic()
                    if now - last_draw >= 0.5:
                        last_draw = now
                        elapsed = now - t0
                        status_box.progress(min(1.0, elapsed / duration), text=f"Recording · {elapsed:.1f}/{duration}s · {len(rows):,} samples · {bad} skipped messages")
                        if rows:
                            preview = pd.DataFrame(rows[-min(len(rows), 3000):])
                            xcol = signal_column(preview)
                            if xcol:
                                xx = pd.to_numeric(preview["pc_elapsed_s"], errors="coerce")
                                yy = pd.to_numeric(preview[xcol], errors="coerce")
                                fig = go.Figure()
                                fig.add_trace(go.Scatter(x=xx, y=yy, mode="lines", name="Incoming EMG", line=dict(width=1.4)))
                                if "smoothed_adc" in preview:
                                    fig.add_trace(go.Scatter(x=xx, y=pd.to_numeric(preview["smoothed_adc"], errors="coerce"), mode="lines", name="Firmware smoothed", line=dict(width=1)))
                                fig.update_layout(height=330, margin=dict(l=10, r=10, t=35, b=10), title="Live waveform", xaxis_title="Dashboard elapsed time (s)", yaxis_title="ADC counts", legend=dict(orientation="h"))
                                plot_box.plotly_chart(fig, width="stretch")
                                arr = yy.dropna().to_numpy()
                                if len(arr):
                                    centered = arr - np.median(arr)
                                    cols = metric_box.columns(3)
                                    cols[0].metric("Live RMS (counts)", f"{np.sqrt(np.mean(centered**2)):.1f}")
                                    cols[1].metric("Live MAV (counts)", f"{np.mean(np.abs(centered)):.1f}")
                                    cols[2].metric("Parsed samples", f"{len(rows):,}")
                                estimate = online_signal_model(rows)
                                model_box.info(
                                    f"**Background model / signal-state estimator:** {estimate['state']}  \n"
                                    f"Rolling RMS: {estimate['rms']:.2f} counts · MAV: {estimate['mav']:.2f} counts · {estimate['confidence']}"
                                    if np.isfinite(estimate["rms"]) else f"**Background model / signal-state estimator:** {estimate['state']}"
                                )
            finally:
                if transport == "USB serial":
                    connection.close()
                if mqtt_client is not None:
                    try:
                        mqtt_client.loop_stop()
                        mqtt_client.disconnect()
                    except Exception:
                        pass

            if not rows:
                st.error("No numeric samples were captured. For MQTT, check broker reachability, credentials, topic and ESP32 publishing. For USB, check COM port and baud.")
            else:
                df = normalize_input_frame(pd.DataFrame(rows))
                if "timestamp_s" not in df or df.timestamp_s.isna().mean() > 0.2:
                    df["timestamp_s"] = df["pc_elapsed_s"] - df["pc_elapsed_s"].iloc[0]
                ts = pd.to_numeric(df["timestamp_s"], errors="coerce")
                dt = ts.diff().dropna()
                if len(dt) == 0 or (dt <= 0).mean() > 0.01 or dt.median() <= 0:
                    df["timestamp_s"] = df["pc_elapsed_s"] - df["pc_elapsed_s"].iloc[0]
                df["exercise"] = exercise
                df["patient"] = st.session_state.patient_name
                df["session_started_at"] = start_wall
                fs = (len(df) - 1) / max(float(df.timestamp_s.max() - df.timestamp_s.min()), 1e-9)
                sid, path, qstatus, notes = save_session(
                    df, st.session_state.patient_name, exercise, start_wall, source_name,
                    summary=f"Skipped non-numeric messages: {bad}. Online estimator is descriptive only."
                )
                st.session_state.last_session_df = df
                st.session_state.last_session_info = {"id": sid, "path": str(path), "exercise": exercise, "fs": fs, "status": qstatus, "notes": notes, "bad": bad, "started": start_wall}
                status_box.success(f"Recording saved and verified: {sid} · {len(df):,} samples · observed {fs:.1f} Hz · {qstatus}")
                st.code(str(path), language="text")
                st.caption(f"CSV exists: {path.is_file()} · file size: {path.stat().st_size:,} bytes · session folder: {SESSION_DIR.resolve()}")
                st.subheader("Immediate session review")
                st.markdown(report_text(df, exercise, fs, qstatus, notes))
                st.download_button("Download this session CSV", df.to_csv(index=False).encode("utf-8"), file_name=f"{sid}.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Wireless/serial recording failed: {type(e).__name__}: {e}")
            st.code(f"App folder: {APP_DIR.resolve()}\nSession folder: {SESSION_DIR.resolve()}\nDatabase: {DB_PATH.resolve()}", language="text")
            st.info("For MQTT, verify broker IP, port, topic, credentials and Wi-Fi network. For USB, close other serial tools and verify baud.")

elif page=="Session analysis":
    st.subheader("Session analysis")
    sessions=load_sessions(st.session_state.patient_name)
    uploaded=st.file_uploader("Load an existing EMG CSV for analysis",type=["csv"])
    selected=None
    if uploaded:
        try: selected=normalize_input_frame(pd.read_csv(uploaded))
        except Exception as e: st.error(f"Could not read CSV: {e}")
    elif len(sessions):
        choice=st.selectbox("Choose a saved session",sessions.id.tolist()[::-1])
        row=sessions[sessions.id==choice].iloc[0]
        try: selected=normalize_input_frame(pd.read_csv(row.csv_path))
        except Exception as e: st.error(f"Could not load session file: {e}")
    if selected is not None:
        xcol=signal_column(selected)
        if xcol:
            y=pd.to_numeric(selected[xcol],errors="coerce")
            fig=go.Figure(); fig.add_trace(go.Scatter(x=selected.timestamp_s,y=y,mode="lines",name=xcol))
            if "smoothed_adc" in selected: fig.add_trace(go.Scatter(x=selected.timestamp_s,y=selected.smoothed_adc,mode="lines",name="Firmware smoothed"))
            fig.update_layout(height=380,title="Recorded EMG channel",xaxis_title="Elapsed time (s)",yaxis_title="ADC counts",margin=dict(l=10,r=10,t=45,b=10))
            st.plotly_chart(fig,width="stretch")
            fs=0
            if len(selected)>1 and selected.timestamp_s.max()>selected.timestamp_s.min():
                fs=(len(selected)-1)/(selected.timestamp_s.max()-selected.timestamp_s.min())
            status,notes=quality_check(selected,fs)
            st.markdown("### Patient-friendly session summary")
            st.markdown(report_text(selected,selected["exercise"].iloc[0] if "exercise" in selected else "Exercise not labelled",fs,status,notes))
            feats=features_for_windows(selected,1.0)
            if len(feats):
                st.markdown("### One-second activity trend")
                fig2=go.Figure(); fig2.add_trace(go.Scatter(x=feats.time_s,y=feats.RMS_counts,mode="lines+markers",name="RMS"))
                fig2.update_layout(height=270,xaxis_title="Time (s)",yaxis_title="RMS (ADC counts)")
                st.plotly_chart(fig2,width="stretch")
                st.download_button("Download window features CSV",feats.to_csv(index=False).encode(),file_name="rehabsense_window_features.csv",mime="text/csv")
        else: st.error("Could not identify a numeric signal column in this CSV.")

elif page=="Progress over time":
    st.subheader("Longitudinal progress")
    sessions=load_sessions(st.session_state.patient_name)
    if sessions.empty:
        st.info("No sessions saved yet. Complete at least two comparable sessions to begin tracking.")
    else:
        ex_filter=st.selectbox("Exercise",["All","Wrist Curl","Biceps Curl"])
        plotdf=sessions if ex_filter=="All" else sessions[sessions.exercise==ex_filter]
        st.caption("Compare like with like: same exercise, electrode placement, posture, device gain, and acquisition settings. These are signal features, not a clinical recovery score.")
        c1,c2,c3=st.columns(3)
        c1.metric("Sessions in view",len(plotdf))
        c2.metric("Median RMS (counts)",f"{plotdf.mean_rms.median():.1f}" if plotdf.mean_rms.notna().any() else "—")
        c3.metric("Sessions requiring review",int(plotdf.quality_status.eq("REVIEW REQUIRED").sum()))
        if len(plotdf):
            fig=go.Figure()
            for ex,g in plotdf.groupby("exercise"):
                fig.add_trace(go.Scatter(x=g.started_at,y=g.mean_rms,mode="lines+markers",name=f"{ex} · RMS"))
            fig.update_layout(height=350,title="Median-centred RMS by session",xaxis_title="Session date/time",yaxis_title="RMS (ADC counts)")
            st.plotly_chart(fig,width="stretch")
            fig2=go.Figure()
            for ex,g in plotdf.groupby("exercise"):
                fig2.add_trace(go.Scatter(x=g.started_at,y=g.sample_rate_hz,mode="lines+markers",name=ex))
            fig2.update_layout(height=260,title="Observed sampling rate by session",xaxis_title="Session date/time",yaxis_title="Hz")
            st.plotly_chart(fig2,width="stretch")
            st.dataframe(plotdf[["started_at","exercise","duration_s","sample_rate_hz","n_samples","quality_status","mean_rms","mean_mav","peak_to_peak","label"]],width="stretch",hide_index=True)
            st.download_button("Export patient progress CSV",plotdf.to_csv(index=False).encode(),file_name="rehabsense_progress.csv",mime="text/csv")
        if len(plotdf)>=2:
            first=plotdf.iloc[0].mean_rms; last=plotdf.iloc[-1].mean_rms
            if pd.notna(first) and pd.notna(last) and first>0:
                st.info(f"RMS feature changed by {(last-first)/first*100:+.1f}% between the first and latest sessions in this view. This is a descriptive signal comparison only, not evidence of clinical recovery.")

elif page=="Dataset & ML lab":
    st.subheader("Dataset & model readiness")
    st.write("This workspace audits labels and prepares session-level features. It intentionally does not issue clinical predictions from unvalidated labels.")
    up=st.file_uploader("Upload labelled session CSV (optional)",type=["csv"],key="mlupload")
    sessions=load_sessions(st.session_state.patient_name)
    st.markdown("### Files on disk")
    csv_files = find_session_csvs()
    st.caption(f"Application directory: {APP_DIR.resolve()}")
    st.caption(f"Session CSV directory: {SESSION_DIR.resolve()}")
    st.caption(f"SQLite database: {DB_PATH.resolve()}")
    if csv_files:
        disk_table = pd.DataFrame([{
            "file": p.name,
            "bytes": p.stat().st_size,
            "modified": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
            "path": str(p.resolve())
        } for p in csv_files])
        st.dataframe(disk_table, width="stretch", hide_index=True)
        csv_blobs = []
        for p in csv_files:
            try:
                one = pd.read_csv(p)
                one["source_file"] = p.name
                csv_blobs.append(one)
            except Exception as exc:
                st.warning(f"Could not read {p.name}: {exc}")
        if csv_blobs:
            combined = pd.concat(csv_blobs, ignore_index=True, sort=False)
            st.download_button(
                "Export combined raw session dataset (CSV)",
                combined.to_csv(index=False).encode("utf-8"),
                file_name="rehabsense_combined_sessions.csv",
                mime="text/csv",
                key="combined_sessions_export"
            )
    else:
        st.warning("No session CSV files exist in the app's session directory yet. Complete a recording and check the verified path shown after save.")
    if not sessions.empty and "csv_exists" in sessions:
        missing = sessions[~sessions["csv_exists"]]
        if not missing.empty:
            st.warning(f"{len(missing)} database session record(s) point to CSV files that are missing. Check whether the project folder was moved.")
    if up:
        try:
            df = normalize_input_frame(pd.read_csv(up))
            st.write("Uploaded file preview")
            st.dataframe(df.head(30), width="stretch")
            st.caption("A single continuous session is not a labelled training dataset. Training needs multiple independent sessions, subject-aware splits, documented labels, and an evaluation set.")
        except Exception as exc:
            st.error(f"Could not parse uploaded CSV: {type(exc).__name__}: {exc}")
    if not sessions.empty:
        st.markdown("### Saved session table")
        st.dataframe(sessions,width="stretch",hide_index=True)
        st.download_button("Export session metadata",sessions.to_csv(index=False).encode(),file_name="rehabsense_session_metadata.csv",mime="text/csv")
    st.markdown("### Background model status")
    st.info("During capture, the app runs a lightweight rolling signal-state estimator that flags very low variation and rail-like values. It is a transparent rule-based baseline, not a trained exercise classifier and not a clinical decision system.")
    st.markdown("### ML implementation status")
    st.warning("No validated classifier is enabled by default. The current dataset labels (such as CORRECT / INCOMPLETE) must be checked by a human and mapped to each session before supervised training. Do not use random train/test splits across windows from the same person; use participant/session-grouped evaluation.")
    st.markdown("Suggested next ML milestone: segment each recording into windows → extract RMS/MAV/waveform length/zero crossings and motion features → obtain clinician-reviewed labels → train a baseline model → evaluate on held-out sessions and participants → only then display model predictions.")

st.divider()
st.caption("RehabSense AI research prototype · sEMG activity features are not direct measurements of muscle force or clinical recovery. Verify electrical safety before human recordings.")
