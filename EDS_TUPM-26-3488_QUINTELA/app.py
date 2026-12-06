import os, secrets, json, time, threading
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from flask import Flask, render_template, redirect, url_for, flash, request, send_from_directory, abort
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from flask_wtf.csrf import CSRFProtect, CSRFError
from werkzeug.security import generate_password_hash, check_password_hash
from sqlalchemy.exc import IntegrityError
from models import db, User
from forms import LoginForm, RegisterForm, ActionForm
from analysis.preprocessing import TelemetryPipeline
from analysis.visualization import ResearchAnalytics
ROOT = Path(__file__).resolve().parent
app = Flask(__name__, instance_relative_config=True)
Path(app.instance_path).mkdir(exist_ok=True)
keyfile = Path(app.instance_path)/'secret.key'
if not os.environ.get('SECRET_KEY') and not keyfile.exists():
    keyfile.write_text(secrets.token_hex(32))
app.config.update(SECRET_KEY=os.environ.get('SECRET_KEY') or keyfile.read_text().strip(), SQLALCHEMY_DATABASE_URI='sqlite:///'+str(Path(app.instance_path)/'app.db'), SQLALCHEMY_TRACK_MODIFICATIONS=False, SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax')
db.init_app(app)
CSRFProtect(app)
login_manager=LoginManager(app)
login_manager.login_view='login'
lock=threading.Lock()
with app.app_context(): db.create_all()
@login_manager.user_loader
def load_user(uid):
    try: return db.session.get(User,int(uid))
    except ValueError: return None
@app.context_processor
def shared(): return dict(action=ActionForm())
@app.errorhandler(CSRFError)
def csrf_error(e): return render_template('error.html',message='Form expired or invalid. Return to the page and try again.'),400
@app.after_request
def no_cache(response):
    if request.endpoint != 'static': response.headers['Cache-Control']='no-store'
    return response
@app.route('/')
def home(): return render_template('home.html')
@app.route('/about')
def about(): return render_template('about.html')
@app.route('/register',methods=['GET','POST'])
def register():
    if current_user.is_authenticated: return redirect(url_for('dashboard'))
    form=RegisterForm()
    if form.validate_on_submit():
        email=form.email.data.strip().lower()
        if User.query.filter_by(email=email).first(): flash('Email already registered.')
        else:
            db.session.add(User(email=email,password=generate_password_hash(form.password.data)))
            try:
                db.session.commit(); flash('Account created. Please sign in.'); return redirect(url_for('login'))
            except IntegrityError: db.session.rollback(); flash('Email already registered.')
    return render_template('auth.html',form=form,heading='Sign up')
@app.route('/login',methods=['GET','POST'])
def login():
    if current_user.is_authenticated: return redirect(url_for('dashboard'))
    form=LoginForm()
    if form.validate_on_submit():
        user=User.query.filter_by(email=form.email.data.strip().lower()).first()
        if user and check_password_hash(user.password,form.password.data):
            login_user(user); return redirect(url_for('dashboard'))
        flash('Invalid email or password.')
    return render_template('auth.html',form=form,heading='Sign in')
@app.post('/logout')
@login_required
def logout():
    logout_user(); return redirect(url_for('signed_out'))
@app.route('/signed-out')
def signed_out(): return render_template('signed_out.html')
def table(name): return pd.read_csv(ROOT/'outputs/tables'/name).to_html(index=False,classes='data',float_format=lambda x:f'{x:.5g}')
@app.route('/dashboard')
@login_required
def dashboard():
    try:
        with lock:
            summary=json.loads((ROOT/'outputs/tables/cleaning_summary.json').read_text())
            tables=[(n,table(f)) for n,f in [('Descriptive statistics','descriptive_statistics.csv'),('Pearson correlations','correlations.csv'),('Distribution and outliers','distribution.csv')]]
            corr=pd.read_csv(ROOT/'outputs/tables/correlations.csv'); r=corr.loc[(corr.group=='All')&(corr.x=='generated_tokens')&(corr.y=='tokens_per_sec'),'pearson_r'].iloc[0]
        return render_template('dashboard.html',summary=summary,tables=tables,r=r)
    except (OSError,ValueError,KeyError,IndexError) as e:
        app.logger.exception('Read failed'); return render_template('error.html',message='Results unavailable. Run analysis to regenerate them.'),503
@app.route('/dataset')
@login_required
def dataset():
    try:
        with lock:
            df=pd.read_csv(ROOT/'data/cleaned_telemetry.csv'); summary=json.loads((ROOT/'outputs/tables/cleaning_summary.json').read_text())
        group=request.args.get('group','All')
        if group not in ['All','Batch 1-8','Batch 16+']: abort(400)
        if group!='All': df=df[df.workload_group==group]
        page=max(1,request.args.get('page',1,type=int)); pages=max(1,(len(df)+49)//50); page=min(page,pages)
        return render_template('dataset.html',summary=summary,group=group,page=page,pages=pages,count=len(df),preview=df.iloc[(page-1)*50:page*50].to_html(index=False,classes='data'))
    except (OSError,ValueError,KeyError): return render_template('error.html',message='Dataset unavailable. Regenerate analysis.'),503
@app.post('/run-analysis')
@login_required
def run_analysis():
    if not lock.acquire(blocking=False): flash('Analysis already running.'); return redirect(url_for('dashboard'))
    try:
        start=time.perf_counter(); df,_,_=TelemetryPipeline().run(); ResearchAnalytics(df).run(); flash(f'Analysis regenerated: {len(df):,} records in {time.perf_counter()-start:.2f} seconds (local server pipeline).')
    except (OSError,ValueError,KeyError): app.logger.exception('Pipeline failed'); flash('Analysis failed. Check source CSV and server terminal.')
    finally: lock.release()
    return redirect(url_for('dashboard'))
@app.route('/visualizations')
@login_required
def visualizations(): return render_template('visualizations.html')
@app.route('/research/<kind>/<name>')
@login_required
def research(kind,name):
    if kind=='data' and name=='cleaned_telemetry.csv': return send_from_directory(ROOT/'data',name,as_attachment=True)
    if kind not in ['static','animations','tables'] or Path(name).suffix not in {'static':['.png'],'animations':['.html'],'tables':['.csv','.json']}[kind]: abort(404)
    return send_from_directory(ROOT/'outputs'/kind,name)
if __name__=='__main__': app.run(debug=False)
