"""Interactive public-facing demo for STAT6387E, Fall 2026."""
import json
from pathlib import Path
import streamlit as st
from inference import predict

st.set_page_config(page_title='NFL Play Success Explorer', page_icon='🏈', layout='wide')

@st.cache_data
def load_bundle():
    return json.loads(Path(__file__).with_name('model_bundle.json').read_text(encoding='utf-8'))

st.title('NFL Play Success Explorer')
st.caption('STAT 6387E capstone | Jason Horne | nflverse 2018–2025')
st.markdown('**Does recent play history improve prediction beyond the current game situation?** Compare fitted models for the probability of positive Expected Points Added (EPA) on a normal offensive run or pass.')
try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error('Model bundle missing. Run the export cell in the trained capstone notebook first.')
    st.stop()

choices = ['Custom scenario'] + [p['label'] for p in bundle['presets']]
selected = st.selectbox('Choose a scenario', choices, index=1 if len(choices)>1 else 0)
if selected == 'Custom scenario':
    current = dict(down=2, ydstogo=7, yardline_100=55, score_differential=0, qtr=2, game_seconds_remaining=1800+420)
    strength = dict(off_strength=0.0, def_strength=0.0, off_prior_games=0, def_prior_games=0)
    previous = dict(is_pass=1, yards_gained=5, epa=0.25, down=1, ydstogo=10, success=1)
else:
    preset = next(p for p in bundle['presets'] if p['label']==selected)
    current, strength, previous = preset['current'], preset['strength'], preset['previous']
    st.caption(f"Retrospective 2025 example: {preset['game_id']}, play {preset['play_id']}. Chosen for a large model difference, not as a representative example. Inputs may be edited.")
key = f'{selected}:'
def int_input(label, k, value, lo, hi):
    return st.number_input(label, min_value=lo, max_value=hi, value=int(value), step=1, key=key+k)
def float_input(label, k, value):
    return st.number_input(label, value=float(value), step=0.01, format='%.6f', key=key+k)

left, right = st.columns([1,1])
with left:
    st.subheader('Current pre-snap situation')
    down = st.selectbox('Down', [1,2,3,4], index=int(current['down'])-1, key=key+'down')
    distance = int_input('Yards to go', 'distance', current['ydstogo'], 1, 99)
    field = int_input('Yards from opponent end zone', 'field', current['yardline_100'], 1, 99)
    st.caption('For example, 20 = opponent’s 20-yard line; 80 = own 20-yard line.')
    score = int_input('Offense score minus defense score', 'score', current['score_differential'], -100, 100)
    quarter = st.selectbox('Quarter (regulation)', [1,2,3,4], index=int(current['qtr'])-1, key=key+'quarter')
    default_clock = max(0, min(900, int(current['game_seconds_remaining'] - (4-int(current['qtr']))*900)))
    clock = st.slider('Seconds remaining in quarter', 0, 900, default_clock, key=key+'clock')
    st.caption(f'Quarter clock: {clock//60}:{clock%60:02d}')
    current = dict(down=down, ydstogo=distance, yardline_100=field, score_differential=score, qtr=quarter, game_seconds_remaining=(4-quarter)*900+clock)
    with st.expander('Team and opponent strength (prior games only)', expanded=True):
        off_count = int_input('Offense prior games', 'off_count', strength['off_prior_games'], 0, 17)
        def_count = int_input('Opponent prior games', 'def_count', strength['def_prior_games'], 0, 17)
        off = float_input('Offense mean EPA per play', 'off', strength['off_strength']) if off_count else 0.0
        defense = float_input('Opponent mean EPA allowed per play', 'def', strength['def_strength']) if def_count else 0.0
        st.caption('Use only earlier completed games in the same season. Positive defensive EPA allowed means the defense has allowed more value to opposing offenses. Zero prior games uses the training pipeline’s neutral placeholder.')
        strength = dict(off_strength=off, def_strength=defense, off_prior_games=off_count, def_prior_games=def_count)
with right:
    st.subheader('Previous offensive play')
    st.caption('The selected GRU uses only the most recent eligible play by the same offense in the same game, even if it occurred on an earlier drive.')
    available = st.checkbox('Previous play available', value=previous is not None, key=key+'available')
    if available:
        p = previous or dict(is_pass=1, yards_gained=0, epa=0.0, down=1, ydstogo=10, success=0)
        kind = st.radio('Previous play type', ['Run','Pass'], index=int(p['is_pass']), horizontal=True, key=key+'kind')
        yards = int_input('Previous yards gained', 'yards', p['yards_gained'], -99, 99)
        epa = float_input('Previous EPA', 'epa', p['epa'])
        pd = st.selectbox('Previous down', [1,2,3,4], index=int(p['down'])-1, key=key+'prev_down')
        dist = int_input('Previous yards to go', 'prev_dist', p['ydstogo'], 1, 99)
        previous = dict(is_pass=int(kind=='Pass'), yards_gained=yards, epa=epa, down=pd, ydstogo=dist, success=int(epa>0))
        st.caption('Previous success is derived from EPA > 0.')
    else:
        previous = None
        st.info('No previous play: the GRU receives the same zero-padded input used during training.')

st.divider()
if distance > field:
    st.warning('Yards to go exceeds the distance to the goal line. Check that this is a plausible football scenario.')
result = predict(bundle, current, strength, previous)
base, mlp, gru = result.values()
st.subheader('Predicted probability of positive EPA')
a,b,c = st.columns(3)
a.metric('Logistic regression', f'{base:.2%}')
b.metric('MLP + team strength', f'{mlp:.2%}')
c.metric('GRU + team strength', f'{gru:.2%}', delta=f'{100*(gru-mlp):+.2f} pp vs MLP', delta_color='off')
for name, value in result.items():
    st.progress(value, text=f'{name}: {value:.2%}')
# Within-model sensitivity, not a causal comparison.
if previous is not None:
    no_history = predict(bundle, current, strength, None)['GRU + team strength']
    st.caption(f'GRU sensitivity check: removing the previous-play input yields {no_history:.2%}. This is a model-input comparison, not a causal effect or necessarily an achievable game situation.')
st.info('Research demonstration only. These are modestly predictive estimates, not guarantees, play-call recommendations, or causal estimates. The current play type is deliberately excluded. Overtime inputs are not supported by this interface.')
with st.expander('Held-out 2025 results and research findings', expanded=True):
    st.table([{'Model': name, **{metric: f'{value:.4f}' for metric, value in metrics.items()}} for name, metrics in bundle['test_metrics'].items()])
    st.markdown('The selected GRU had the highest observed test ROC-AUC. Its advantage over logistic regression was 0.01694 (95% game-bootstrap CI: 0.01279 to 0.02106). Its advantage over the MLP with team strength was 0.00201 (95% CI: −0.00031 to 0.00443). The latter interval includes zero; the added value of history is not established.')
    st.caption('32,813 test plays, 272 games, 1,000 paired game bootstrap samples. Models trained on 2018–2023; selected with 2024 validation data. Classification threshold: 0.50.')
    st.markdown('Data: [nflverse play-by-play releases](https://github.com/nflverse/nflverse-data/releases/tag/pbp). Success is positive EPA. The demonstration uses frozen model parameters and NumPy inference; no model is retrained by the app.')
