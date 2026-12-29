"""Daily build: download box scores, refit the model, add injuries and FanDuel lines, write site/index.html."""
import os, json, math, re, unicodedata, datetime as dt
from collections import defaultdict, deque
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, requests
from scipy.optimize import minimize
from scipy.stats import nbinom, poisson

ET = ZoneInfo('America/New_York')
NOW = dt.datetime.now(ET); TODAY = NOW.date()
SEASON = TODAY.year + 1 if TODAY.month >= 9 else TODAY.year
S = ['pts','reb','ast','fg3m','stl','blk','tov','fgm','fga','ftm']
COLS = ['points','rebounds','assists','three_point_field_goals_made','steals','blocks','turnovers','field_goals_made','field_goals_attempted','free_throws_made']
VD = np.array([115,44,26,13,8,5,14,42,89,18.])
A = json.load(open('arena.json')); ARENA, ALT = A['arena'], A['alt']
MARKETS = {'player_points':'pts','player_rebounds':'reb'}   # each extra market costs more API credits
BASE = 'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/'

def parquet(tag, name):
    if not os.path.exists(name):
        r = requests.get(f'{BASE}{tag}/{name}', timeout=120); r.raise_for_status()
        open(name, 'wb').write(r.content)
    return pd.read_parquet(name)

years = range(SEASON-3, SEASON+1)
box = pd.concat([parquet('espn_nba_player_boxscores', f'player_box_{y}.parquet') for y in years])
box = box[box.season_type.isin([2,3,5]) & box.team_abbreviation.isin(ARENA) & box.opponent_team_abbreviation.isin(ARENA)]
box = box.sort_values(['game_date','game_id'], kind='stable')

def km(a, b):
    a, b = ARENA[a], ARENA[b]; r = math.pi/180
    h = math.sin((b[0]-a[0])*r/2)**2 + math.cos(a[0]*r)*math.cos(b[0]*r)*math.sin((b[1]-a[1])*r/2)**2
    return 12742*math.asin(math.sqrt(h))

class Player:
    def __init__(s, pos):
        s.pos=pos; s.n=0; s.min=None; s.last=0; s.st=deque(maxlen=10); s.L=np.zeros(11); s.F=np.zeros(11)
        s.season=None; s.C=np.zeros(11); s.gp=0; s.h2h={}; s.log=deque(maxlen=10); s.lastdate=None; s.team=None; s.miss=0; s.since=99
    def rate(s, prior): return (s.L[:10] + prior*200) / (s.L[10] + 200)
    def ratio(s, v, prior, k):   # log of a recent per-minute rate against the long-term rate
        base = s.rate(prior); eps = prior*0.15 + 0.002
        return np.log(((v[:10] + base*k)/(v[10]+k) + eps) / (base + eps))
    def feats(s, season, prior):
        cur = s.season == season
        return dict(min=s.min, lastd=s.last-s.min, sznd=(s.C[10]/s.gp - s.min) if cur and s.gp else 0.0,
                    starter=float(np.mean(s.st)), rate=s.rate(prior), form=s.ratio(s.F, prior, 60),
                    cur=s.ratio(s.C, prior, 250) if cur else np.zeros(10), miss=s.miss)

class Team:
    def __init__(s): s.pace=deque(maxlen=20); s.net=deque(maxlen=30); s.dates=[]; s.loc=None; s.al={p:deque(maxlen=20) for p in 'GFC'}

players, teams = {}, defaultdict(Team)
pos_tot = {p: np.zeros(11)+1e-9 for p in 'GFC'}
def prior(pos): t = pos_tot[pos]; return t[:10]/t[10] if t[10] > 1 else VD/240
def dfn(t, pos):
    al = teams[t].al[pos]
    if not al: return np.zeros(10)
    v = np.sum(al, axis=0); p = prior(pos)
    return np.log((v[:10] + p*100) / ((v[10]+100)*p))
def pace_net(t):
    T = teams[t]
    return (float(np.mean(T.pace)) if T.pace else 99.0, float(np.mean(T.net)) if T.net else 0.0)

def schedule(T, team, date, host):
    past = T.dates[-8:]
    rest = min(10, (date-past[-1]).days - 1) if past else 3
    g7 = sum((date-d).days <= 6 for d in past)
    prev = T.loc if rest <= 4 and T.loc else team
    return rest, g7, km(prev, host), max(0, ARENA[host][2]-ARENA[prev][2])

def pos_of(x):
    x = str(x); return 'C' if x == 'C' else 'G' if 'G' in x else 'F'

rows = []
for (date, gid), g in box.groupby(['game_date','game_id'], sort=False):
    season = int(g.season.iloc[0])
    sides = {t: d for t, d in g.groupby('team_abbreviation')}
    if len(sides) != 2: continue
    host = next((t for t, d in sides.items() if d.home_away.iloc[0] == 'home'), list(sides)[0])
    played = {t: d[(d.minutes > 0)] for t, d in sides.items()}
    if any(len(d) < 5 for d in played.values()): continue
    snap = {t: pace_net(t) for t in sides}
    for t, d in sides.items():   # features, using only games before this one
        o = next(x for x in sides if x != t); T = teams[t]; here = set(played[t].athlete_id)
        rest, g7, trav, tzE = schedule(T, t, date, host)
        missing = [(i,q) for i,q in players.items() if q.team == t and i not in here and q.since < 10 and q.min >= 12 and (date-q.lastdate).days <= 30]
        pace = (snap[t][0]+snap[o][0])/2
        margin = snap[t][1]-snap[o][1] + (2.5 if t == host else -2.5)
        for r in played[t].itertuples():
            p = players.get(r.athlete_id)
            if p is None or p.n < 5 or season < SEASON-2: continue
            f = p.feats(season, prior(p.pos))
            vmin = sum(q.min for _,q in missing)
            x = dict(last_d=f['lastd'], szn_d=f['sznd'], starter=f['starter'], home=.5 if t == host else -.5,
                     b2b=float(rest == 0), long=float(rest >= 3), g7=g7-2.5, trav=trav/1000, tzE=tzE,
                     alt=0 if t == host else ALT.get(host, 0), pace=math.log(pace/99.3), margin=margin/10,
                     blow=abs(margin)/10*(p.min-24)/10, back=float(p.miss >= 3), vmin=vmin/48,
                     vmin_bench=vmin/48*max(0, 28-p.min)/10, vpos=sum(q.min for _,q in missing if q.pos == p.pos)/48, base_min=p.min)
            vac = sum((q.min*q.rate(prior(q.pos)) for _,q in missing), np.zeros(10))/VD
            h = p.h2h.get(o); h2h = p.ratio(h, prior(p.pos), 150) if h is not None else np.zeros(10); d_ = dfn(o, p.pos)
            for i, s in enumerate(S):
                x['def_'+s], x['vac_'+s], x['form_'+s], x['h2h_'+s], x['cur_'+s] = d_[i], vac[i], f['form'][i], h2h[i], f['cur'][i]
            y = np.array([getattr(r, c) for c in COLS], float)
            szn = p.C[:10]/p.gp if p.season == season and p.gp else None
            last10 = np.mean([l[1] for l in p.log], axis=0)
            rows.append((season, x, p.min, p.rate(prior(p.pos)), float(r.minutes), np.nan_to_num(y), szn, last10))
    for t, d in sides.items():   # update state
        o = next(x for x in sides if x != t); T = teams[t]; pl = played[t]; ot = played[o]
        poss = pl.field_goals_attempted.sum()-pl.offensive_rebounds.sum()+pl.turnovers.sum()+.44*pl.free_throws_attempted.sum()
        T.pace.append(poss*240/max(pl.minutes.sum(), 200)); T.net.append(pl.points.sum()-ot.points.sum())
        T.dates.append(date); T.loc = host
        here = set(pl.athlete_id)
        for i, q in players.items():
            if q.team == t and i not in here: q.miss += 1; q.since += 1
        allowed = {k: np.zeros(11) for k in 'GFC'}
        for r in d.itertuples():
            p = players.get(r.athlete_id)
            if p is None:
                if not r.minutes > 0: continue
                p = players[r.athlete_id] = Player(pos_of(r.athlete_position_abbreviation))
            p.team = t; p.name = r.athlete_display_name
            if not r.minutes > 0: continue
            y = np.nan_to_num(np.array([getattr(r, c) for c in COLS], float)); v = np.append(y, r.minutes)
            if p.season != season: p.season = season; p.C = np.zeros(11); p.gp = 0
            p.min = r.minutes if p.min is None else p.min + .15*(r.minutes-p.min)
            p.last = r.minutes; p.lastdate = date; p.miss = 0; p.since = 0; p.n += 1; p.gp += 1
            p.st.append(float(r.starter)); p.L = p.L*.977 + v; p.F = p.F*.87 + v; p.C += v
            p.h2h[o] = p.h2h.get(o, np.zeros(11))*.8 + v
            p.log.append((date, y, int(r.minutes), ('' if t == host else '@')+o))
            p.__dict__.setdefault('vsl', defaultdict(lambda: deque(maxlen=6)))[o].append([date.strftime('%m/%d/%y')] + [int(v) for v in y])
            pos_tot[p.pos] += v; allowed[p.pos] += v
        for k in 'GFC': teams[o].al[k].append(allowed[k])

# ---------- fit ----------
MF = ['last_d','szn_d','starter','home','b2b','long','g7','margin','blow','back','vmin','vmin_bench','vpos','base_min']
train = [r for r in rows if r[0] < SEASON]; test = [r for r in rows if r[0] == SEASON]
means = {k: float(np.mean([r[1][k] for r in train])) for k in train[0][1]}
def mat(rs, f): return np.array([[r[1][k] for k in f] for r in rs])
X = np.column_stack([np.ones(len(train)), mat(train, MF)])
mc = np.linalg.lstsq(X, np.array([r[4]-r[2] for r in train]), rcond=None)[0]
def minutes(rs): return np.clip(np.array([r[2] for r in rs]) + mc[0] + mat(rs, MF) @ mc[1:], 1, 42)
mtr, mte = minutes(train), minutes(test)
rm, disp, mu_te = {}, {}, {}
for i, s in enumerate(S):
    f = ['home','b2b','long','g7','trav','tzE','alt','pace','margin','back',f'def_{s}',f'vac_{s}','vmin',f'form_{s}',f'h2h_{s}',f'cur_{s}']
    off = np.log(np.maximum(np.array([r[3][i] for r in train])*mtr, .02))
    y = np.array([r[5][i] for r in train]); M = mat(train, f); mean = M.mean(0); Z = np.column_stack([np.ones(len(M)), M-mean])
    def loss(b):
        eta = off + Z @ b; mu = np.exp(np.clip(eta, -10, 6))
        reg = b.copy(); reg[0] = 0
        return (np.sum(mu - y*eta) + 5*reg@reg)/len(y), (Z.T @ (mu-y) + 10*reg)/len(y)
    b = minimize(loss, np.zeros(Z.shape[1]), jac=True, method='L-BFGS-B', options={'maxiter':500}).x
    rm[s] = {'f': f, 'c': b[1:].tolist(), 'i': float(b[0]-mean @ b[1:])}
    pred = lambda rs, m: np.maximum(np.array([r[3][i] for r in rs])*m, .02)*np.exp(rm[s]['i']+mat(rs, f) @ b[1:])
    mu = pred(train, mtr); mu_te[s] = pred(test, mte)
    disp[s] = (mu, y)
pra = sum(disp[s][0] for s in S[:3]), sum(disp[s][1] for s in S[:3]); disp['pra'] = pra
mu_te['pra'] = sum(mu_te[s] for s in S[:3])
for s,(mu,y) in list(disp.items()):
    a, c = np.linalg.lstsq(np.column_stack([mu, mu**2]), (y-mu)**2, rcond=None)[0]
    if c < 0: a, c = float(np.sum(mu*(y-mu)**2)/np.sum(mu**2)), 0.0
    disp[s] = [round(float(a),4), round(float(c),4)]

keep = [k for k, r in enumerate(test) if mte[k] >= 20 and r[6] is not None]
bt = {'res': {}, 'cov': {}, 'n': len(keep), 'train': len(train)}
def tot(v, s): return v[0]+v[1]+v[2] if s == 'pra' else v[S.index(s)]
for s in ['pts','reb','ast','fg3m','stl','blk','tov','fgm','fga','ftm','pra']:
    if not keep: bt['res'][s] = [0,0,0]; continue
    y = np.array([tot(test[k][5], s) for k in keep]); mu = mu_te[s][keep]
    bt['res'][s] = [round(float(np.mean(np.abs(y-v))),3) for v in (mu, np.array([tot(test[k][6],s) for k in keep]), np.array([tot(test[k][7],s) for k in keep]))]
    a, c = disp[s]; var = np.maximum(a*mu+c*mu*mu, mu*1.0001); p = mu/var; r = mu*p/(1-p)
    bt['cov'][s] = float(np.mean((y >= nbinom.ppf(.1,r,p)) & (y <= nbinom.ppf(.9,r,p))))

# ---------- upcoming games ----------
sch = parquet('espn_nba_schedules', f'nba_schedule_{SEASON}.parquet')
games = []
for r in sch.sort_values('date').itertuples():
    t = pd.Timestamp(r.date).tz_convert(ET)
    if r.home_abbreviation in ARENA and r.away_abbreviation in ARENA and 0 <= (t.date()-TODAY).days <= 14 and r.status_type_state != 'post':
        games.append({'d': str(t.date()), 't': t.strftime('%-I:%M %p'), 'h': r.home_abbreviation, 'a': r.away_abbreviation, 'n': bool(r.neutral_site)})

# ---------- team score model (no betting lines involved) ----------
off, dfs = defaultdict(float), defaultdict(float); LG, last_season, errs = 114.0, None, []
def expected(h, a, neutral):
    e = 0 if neutral else 1.3
    return LG + off[h] - dfs[a] + e, LG + off[a] - dfs[h] - e
for (date, gid), g in box.groupby(['game_date','game_id'], sort=False):
    pts = g.groupby('team_abbreviation').points.sum()
    if len(pts) != 2: continue
    h = next((r.team_abbreviation for r in g.itertuples() if r.home_away == 'home'), pts.index[0]); a = next(t for t in pts.index if t != h)
    season = int(g.season.iloc[0])
    if season != last_season:
        for t in list(off): off[t] *= .6; dfs[t] *= .6
        last_season = season
    eh, ea = expected(h, a, False)
    if season == SEASON: errs.append((abs((pts[h]-pts[a])-(eh-ea)), abs(pts[h]+pts[a]-(eh+ea))))
    for t, o_, act, ex in ((h, a, pts[h], eh), (a, h, pts[a], ea)):
        off[t] += .06*(act-ex); dfs[o_] -= .06*(act-ex)
    LG += .01*((pts[h]+pts[a])/2 - LG)
for g in games:
    eh, ea = expected(g['h'], g['a'], g['n']); g['margin'] = round(float(eh-ea),1); g['total'] = round(float(eh+ea),1)
score_err = [round(float(np.mean([e[0] for e in errs])),1), round(float(np.mean([e[1] for e in errs])),1)] if errs else None

# ---------- injuries ----------
def norm(n):
    n = unicodedata.normalize('NFKD', n).encode('ascii','ignore').decode().lower()
    return re.sub(r'\b(jr|sr|ii|iii|iv)\b|[^a-z]', '', n)
injuries, injok = {}, False
try:
    j = requests.get('https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries', timeout=30); j.raise_for_status()
    for team in j.json()['injuries']:
        for x in team.get('injuries', []):
            injuries[norm(x['athlete']['displayName'])] = x.get('status', '')
    injok = bool(injuries)
except Exception as e:
    print('WARNING: injury feed failed:', e)

# ---------- page data ----------
out_players = []; players_by = {int(i): p for i, p in players.items()}
for i, p in players.items():
    if p.season != SEASON or p.n < 1: continue
    f = p.feats(SEASON, prior(p.pos)); status = injuries.get(norm(p.name), '')
    out = status.lower().startswith(('out','doubtful','suspen')) or (p.miss >= 3 and not status)
    rd = lambda v: [round(float(z),5) for z in v]
    out_players.append({'id': int(i), 'name': p.name, 'team': p.team, 'pos': p.pos, 'n': p.n, 'gp': p.gp,
        'min': round(float(f['min']),2), 'lastd': round(float(f['lastd']),2), 'sznd': round(float(f['sznd']),2), 'starter': f['starter'],
        'rate': rd(f['rate']), 'form': rd(f['form']), 'cur': rd(f['cur']),
        'h2h': {o: rd(p.ratio(h, prior(p.pos), 150)) for o,h in p.h2h.items()},
        'avg': rd(p.C[:10]/p.gp), 'avgmin': round(float(p.C[10]/p.gp),1), 'miss': p.miss, 'rec10': p.since < 10,
        'miss3': bool(out), 'inj': status if status and not out else '', 'last': p.lastdate.strftime('%b %-d'),
        'log': [[d.strftime('%m/%d'), o, m] + [int(v) for v in y] for d,y,m,o in p.log]})
tm = {}
names = dict(zip(box.team_abbreviation, box.team_display_name))
for t in ARENA:
    pc, net = pace_net(t); T = teams[t]
    tm[t] = {'name': names.get(t,t), 'pace': pc, 'net': net, 'dates': [str(d) for d in T.dates[-8:]], 'loc': T.loc,
             'dfn': {k: [round(float(z),4) for z in dfn(t,k)] for k in 'GFC'}}

# ---------- history against upcoming opponents, defence rankings, track record ----------
opps = defaultdict(set)
for g in games: opps[g['h']].add(g['a']); opps[g['a']].add(g['h'])
for q in out_players:
    v = getattr(players_by[q['id']], 'vsl', {})
    q['vs'] = {o: list(v[o]) for o in opps[q['team']] if o in v}
def allowed_(t, ks, i):
    v = [sum(x) for x in zip(*[[a[i] for a in list(teams[t].al[k])[-10:]] for k in ks])]
    return float(np.mean(v)) if v else 0.0
DEF = {'Points':(0,'GFC'), 'Rebounds':(1,'GFC'), 'Assists':(2,'GFC'), '3-pointers':(3,'GFC'),
       'Points to guards':(0,'G'), 'Points to forwards':(0,'F'), 'Points to centers':(0,'C')}
defense = {t: {} for t in ARENA}
for label, (i, ks) in DEF.items():
    vals = {t: allowed_(t, ks, i) for t in ARENA}
    for n, t in enumerate(sorted(ARENA, key=vals.get), 1): defense[t][label] = [round(vals[t],1), n]
record = {}
for s in ['pts','reb','ast','fg3m','pra']:
    bins = [[0,0],[0,0],[0,0]]
    if keep:
        y = np.array([tot(test[k][5], s) for k in keep]); mu = mu_te[s][keep]; ln = np.floor([tot(test[k][6], s) for k in keep]) + .5
        a, c = disp[s]; var = np.maximum(a*mu+c*mu*mu, mu*1.0001); p = mu/var; r = mu*p/(1-p)
        po = nbinom.sf(np.floor(ln), r, p); conf = np.maximum(po, 1-po); hit = (y > ln) == (po >= .5)
        for n, sel in enumerate((conf < .6, (conf >= .6) & (conf < .7), conf >= .7)): bins[n] = [int(hit[sel].sum()), int(sel.sum())]
    record[s] = bins

# ---------- FanDuel lines (cached per day so re-runs don't spend more credits) ----------
try: cache = json.load(open('lines.json'))
except Exception: cache = {}
if cache.get('date') != str(TODAY): cache = {'date': str(TODAY), 'events': [], 'lines': [], 'at': ''}
key, note = os.environ.get('ODDS_API_KEY'), 'No FanDuel lines posted yet for today.'
ids = {norm(p['name']): p['id'] for p in out_players}
full = {norm(v['name']): k for k,v in tm.items()}; full[norm('Los Angeles Clippers')] = 'LAC'
if not key: note = 'Add your ODDS_API_KEY secret to turn on picks.'
else:
    try:
        api = 'https://api.the-odds-api.com/v4/sports/basketball_nba/events'
        r = requests.get(api, params={'apiKey': key}, timeout=30); r.raise_for_status()
        for ev in r.json():
            start = pd.Timestamp(ev['commence_time']).tz_convert(ET)
            if start.date() != TODAY or start <= NOW or ev['id'] in cache['events']: continue
            o = requests.get(f"{api}/{ev['id']}/odds", params={'apiKey': key, 'regions': 'us', 'bookmakers': 'fanduel', 'markets': ','.join(MARKETS), 'oddsFormat': 'american'}, timeout=30)
            o.raise_for_status(); found = {}
            for bk in o.json().get('bookmakers', []):
                for m in bk['markets']:
                    for x in m['outcomes']:
                        e = found.setdefault((x['description'], m['key'], x['point']), {})
                        e[x['name'].lower()] = x['price']
            for (name, mk, pt), e in found.items():
                if norm(name) in ids and 'over' in e and 'under' in e:
                    cache['lines'].append({'id': ids[norm(name)], 's': MARKETS[mk], 'line': pt, 'over': e['over'], 'under': e['under'],
                        'h': full.get(norm(ev['home_team'])), 'a': full.get(norm(ev['away_team'])), 'd': str(TODAY), 'start': ev['commence_time']})
            if found: cache['events'].append(ev['id']); cache['at'] = NOW.strftime('%-I:%M %p ET')
            print('credits remaining:', o.headers.get('x-requests-remaining'))
    except Exception as e:
        print('WARNING: odds feed failed:', re.sub(r'apiKey=[^&\s]+', 'apiKey=***', str(e))); note = 'FanDuel lines could not be loaded. Check the key and remaining credits.'
json.dump(cache, open('lines.json','w'))

asof = box.game_date.max()
DATA = {'stats': S, 'asof': asof.strftime('%B %-d, %Y'), 'built': NOW.strftime('%b %-d, %-I:%M %p'), 'lgpace': float(np.mean([tm[t]['pace'] for t in tm])),
        'players': out_players, 'teams': tm, 'games': games, 'arena': ARENA, 'alt': ALT, 'disp': disp, 'means': means,
        'minm': {'f': MF, 'c': mc[1:].tolist(), 'i': float(mc[0])}, 'rm': rm, 'bt': bt, 'injok': injok,
        'def': defense, 'record': record, 'scoreErr': score_err, 'lines': cache['lines'], 'linesAt': cache['at'], 'linesNote': note}
assert games and len(out_players) > 200, 'not enough data; keeping the previous site'
os.makedirs('site', exist_ok=True)
page = open('template.html', encoding='utf-8').read().replace('__DATA__', json.dumps(DATA, separators=(',',':'), allow_nan=False).replace('</','<\\/'))
open('site/index.html','w',encoding='utf-8').write(page)
open('site/version.txt','w').write(DATA['built'])
print('built', len(out_players), 'players,', len(games), 'games,', len(cache['lines']), 'lines; injuries ok:', injok)
print('MAE model/season/last10:', {s: bt['res'][s] for s in ['pts','reb','ast','pra']}, 'coverage', {s: round(bt['cov'].get(s,0),2) for s in ['pts','reb']})
