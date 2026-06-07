from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
import numpy as np, pandas as pd, joblib, os, json
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
import random, string

app = Flask(__name__)
app.secret_key = 'amu_house_predict_2024_secret'

# ── Load model ──
bundle      = joblib.load(os.path.join(os.path.dirname(__file__), 'model_bundle.pkl'))
model       = bundle['model']
feature_cols= bundle['feature_cols']
encoders    = bundle['encoders']
cat_cols    = bundle['cat_cols']

# ── In-memory "database" ──
USERS = {}   # {email: {name,email,password_hash,phone,joined,saved,listings}}
LISTINGS = [
    {"id":"L001","title":"Modern Villa in Bole","city":"Addis Ababa","zone":"Bole",
     "price":12500000,"beds":4,"baths":3,"area":280,"type":"Villa","status":"For Sale",
     "year":2019,"qual":9,"image":"house1","desc":"Stunning modern villa in the heart of Bole with contemporary architecture, spacious living areas, and a beautiful garden. Features high-end finishes throughout.","agent":"Abebe Girma","agent_phone":"+251911234567"},
    {"id":"L002","title":"Luxury Apartment Kirkos","city":"Addis Ababa","zone":"Kirkos",
     "price":7800000,"beds":3,"baths":2,"area":160,"type":"Apartment","status":"For Sale",
     "year":2021,"qual":8,"image":"house2","desc":"High-rise luxury apartment with panoramic city views. Modern open-plan kitchen, marble floors, and 24/7 security.","agent":"Tigist Haile","agent_phone":"+251922345678"},
    {"id":"L003","title":"Cozy Home in Hawassa","city":"Hawassa","zone":"Zone 1",
     "price":3200000,"beds":3,"baths":2,"area":120,"type":"Condominium","status":"For Sale",
     "year":2018,"qual":7,"image":"house3","desc":"Well-maintained family home near Lake Hawassa. Quiet neighborhood, good schools nearby, and easy access to the city center.","agent":"Solomon Tadesse","agent_phone":"+251933456789"},
    {"id":"L004","title":"Grand Villa Bahir Dar","city":"Bahir Dar","zone":"Zone 2",
     "price":9100000,"beds":5,"baths":4,"area":320,"type":"Villa","status":"For Sale",
     "year":2020,"qual":9,"image":"house4","desc":"Magnificent villa near Lake Tana with breathtaking water views, private pool, and lush landscaping. Perfect for families seeking luxury.","agent":"Meron Bekele","agent_phone":"+251944567890"},
    {"id":"L005","title":"City Apartment Adama","city":"Adama","zone":"Central",
     "price":4500000,"beds":2,"baths":2,"area":95,"type":"Apartment","status":"For Rent",
     "year":2022,"qual":8,"image":"house5","desc":"Brand new apartment in central Adama. Modern finishes, underground parking, gym and swimming pool in the building.","agent":"Dawit Alemu","agent_phone":"+251955678901"},
    {"id":"L006","title":"Heritage House Gondar","city":"Gondar","zone":"Zone 3",
     "price":5600000,"beds":4,"baths":3,"area":200,"type":"Town House","status":"For Sale",
     "year":2016,"qual":7,"image":"house6","desc":"Charming house blending traditional Gondarine architecture with modern amenities, situated close to the Royal Enclosure.","agent":"Abeba Worku","agent_phone":"+251966789012"},
    {"id":"L007","title":"New Build Mekelle","city":"Mekelle","zone":"Eastern",
     "price":6200000,"beds":3,"baths":3,"area":175,"type":"Villa","status":"For Sale",
     "year":2023,"qual":8,"image":"house7","desc":"Freshly built modern villa in a quiet residential area. Energy-efficient design, solar panels, rainwater harvesting system.","agent":"Yonas Tesfay","agent_phone":"+251977890123"},
    {"id":"L008","title":"Penthouse Dire Dawa","city":"Dire Dawa","zone":"Zone 2",
     "price":8900000,"beds":3,"baths":3,"area":210,"type":"Penthouse","status":"For Sale",
     "year":2022,"qual":9,"image":"house8","desc":"Exclusive penthouse with a 360-degree rooftop terrace, floor-to-ceiling windows and stunning views of Dire Dawa city.","agent":"Fatima Ahmed","agent_phone":"+251988901234"},
    {"id":"L009","title":"Family Home Jimma","city":"Jimma","zone":"Southern",
     "price":2800000,"beds":4,"baths":2,"area":145,"type":"Condominium","status":"For Sale",
     "year":2017,"qual":6,"image":"house9","desc":"Spacious family home in a peaceful Jimma neighborhood. Large backyard, fruit trees, and a separate guest room.","agent":"Gemechu Negash","agent_phone":"+251999012345"},
    {"id":"L010","title":"Modern Duplex Harar","city":"Harar","zone":"Northern",
     "price":5100000,"beds":4,"baths":3,"area":190,"type":"Town House","status":"For Rent",
     "year":2021,"qual":8,"image":"house10","desc":"Contemporary duplex near the famous Harar Jugol walled city. Two-floor living with private entrances, ideal for extended families.","agent":"Amina Ibrahim","agent_phone":"+251900123456"},
    {"id":"L011","title":"Budget Apartment Arba Minch","city":"Arba Minch","zone":"Zone 1",
     "price":1900000,"beds":2,"baths":1,"area":70,"type":"Apartment","status":"For Sale",
     "year":2019,"qual":6,"image":"house11","desc":"Affordable starter apartment near Arba Minch University. Good transport links and peaceful environment between the two lakes.","agent":"Belay Desta","agent_phone":"+251911234560"},
    {"id":"L012","title":"Executive Villa Yeka","city":"Addis Ababa","zone":"Yeka",
     "price":18500000,"beds":6,"baths":5,"area":450,"type":"Villa","status":"For Sale",
     "year":2022,"qual":10,"image":"house12","desc":"The pinnacle of luxury living in Yeka. Six bedrooms, home theater, wine cellar, infinity pool, and fully landscaped grounds with mountain views.","agent":"Tigist Haile","agent_phone":"+251922345678"},
]

def predict_price(form_data):
    year_built  = int(form_data.get('year_built', 2010))
    year_remod  = int(form_data.get('year_remod', 2015))
    gr_liv_area = int(form_data.get('gr_liv_area', 150))
    total_bsmt  = int(form_data.get('total_bsmt_sf', 80))
    garage_cars = int(form_data.get('garage_cars', 1))
    full_bath   = int(form_data.get('full_bath', 2))
    bedroom     = int(form_data.get('bedroom_abvgr', 3))
    fireplaces  = int(form_data.get('fireplaces', 0))
    lot_area    = int(form_data.get('lot_area', 200))
    totrms      = int(form_data.get('totrms_abvgrd', 6))
    overall_qual= int(form_data.get('overall_qual', 6))
    overall_cond= int(form_data.get('overall_cond', 5))

    row = {
        'City': form_data.get('city','Addis Ababa'),
        'Zone': form_data.get('zone','Bole'),
        'MSZoning': form_data.get('ms_zoning','Residential High'),
        'LotArea': lot_area, 'BldgType': form_data.get('bldg_type','Villa'),
        'HouseStyle': form_data.get('house_style','2-Story'),
        'OverallQual': overall_qual, 'OverallCond': overall_cond,
        'RoofStyle': form_data.get('roof_style','Flat'),
        'Exterior1st': form_data.get('exterior1st','Plastered'),
        'Foundation': form_data.get('foundation','Concrete'),
        'TotalBsmtSF': total_bsmt, 'HeatingQC': form_data.get('heating_qc','Gd'),
        'GrLivArea': gr_liv_area, 'FullBath': full_bath,
        'BedroomAbvGr': bedroom, 'KitchenQual': form_data.get('kitchen_qual','Gd'),
        'TotRmsAbvGrd': totrms, 'Fireplaces': fireplaces,
        'GarageType': form_data.get('garage_type','Attached'), 'GarageCars': garage_cars,
        'HouseAge': 2024-year_built, 'YearsSinceRemod': 2024-year_remod,
        'TotalSF': gr_liv_area+total_bsmt, 'QualCondScore': overall_qual*overall_cond,
    }
    for col in cat_cols:
        if col in row:
            le = encoders[col]; val = str(row[col])
            row[col] = int(le.transform([val])[0]) if val in le.classes_ else 0
    df_row = pd.DataFrame([{c: row[c] for c in feature_cols}])
    return float(np.expm1(model.predict(df_row)[0]))

# ── AUTH ROUTES ──
@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email','').lower().strip()
        pwd   = request.form.get('password','')
        if email in USERS and check_password_hash(USERS[email]['password_hash'], pwd):
            session['user'] = email
            return jsonify({'success': True, 'redirect': url_for('dashboard')})
        return jsonify({'success': False, 'error': 'Invalid email or password'})
    return render_template('auth.html', mode='login')

@app.route('/signup', methods=['GET','POST'])
def signup():
    if request.method == 'POST':
        name  = request.form.get('name','').strip()
        email = request.form.get('email','').lower().strip()
        pwd   = request.form.get('password','')
        phone = request.form.get('phone','').strip()
        if not name or not email or not pwd:
            return jsonify({'success': False, 'error': 'All fields are required'})
        if email in USERS:
            return jsonify({'success': False, 'error': 'Email already registered'})
        if len(pwd) < 6:
            return jsonify({'success': False, 'error': 'Password must be at least 6 characters'})
        USERS[email] = {'name': name, 'email': email, 'phone': phone,
            'password_hash': generate_password_hash(pwd),
            'joined': datetime.now().strftime('%B %Y'),
            'saved': [], 'listings': [], 'role': 'buyer'}
        session['user'] = email
        return jsonify({'success': True, 'redirect': url_for('dashboard')})
    return render_template('auth.html', mode='signup')

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('index'))

# ── MAIN ROUTES ──
@app.route('/')
def index():
    user = USERS.get(session.get('user'))
    featured = LISTINGS[:6]
    cities = list(set(l['city'] for l in LISTINGS))
    stats = {'listings': len(LISTINGS), 'cities': len(cities),
             'sold': 847, 'agents': 124}
    return render_template('index.html', listings=featured, stats=stats,
                           user=user, bundle=bundle)

@app.route('/listings')
def listings():
    user    = USERS.get(session.get('user'))
    city    = request.args.get('city','')
    ptype   = request.args.get('type','')
    status  = request.args.get('status','')
    minp    = request.args.get('min_price','')
    maxp    = request.args.get('max_price','')
    beds    = request.args.get('beds','')
    q       = request.args.get('q','').lower()
    result  = LISTINGS[:]
    if city:   result = [l for l in result if l['city']==city]
    if ptype:  result = [l for l in result if l['type']==ptype]
    if status: result = [l for l in result if l['status']==status]
    if minp:   result = [l for l in result if l['price']>=int(minp)]
    if maxp:   result = [l for l in result if l['price']<=int(maxp)]
    if beds:   result = [l for l in result if l['beds']>=int(beds)]
    if q:      result = [l for l in result if q in l['title'].lower() or q in l['city'].lower() or q in l['zone'].lower()]
    cities = sorted(set(l['city'] for l in LISTINGS))
    types  = sorted(set(l['type'] for l in LISTINGS))
    return render_template('listings.html', listings=result, user=user,
                           cities=cities, types=types,
                           filters={'city':city,'type':ptype,'status':status,
                                    'min_price':minp,'max_price':maxp,'beds':beds,'q':q})

@app.route('/listing/<lid>')
def listing_detail(lid):
    user    = USERS.get(session.get('user'))
    listing = next((l for l in LISTINGS if l['id']==lid), None)
    if not listing: return redirect(url_for('listings'))
    similar = [l for l in LISTINGS if l['city']==listing['city'] and l['id']!=lid][:3]
    saved   = lid in (user['saved'] if user else [])
    return render_template('listing_detail.html', listing=listing,
                           similar=similar, user=user, saved=saved, bundle=bundle)

@app.route('/save-listing/<lid>', methods=['POST'])
def save_listing(lid):
    if not session.get('user'):
        return jsonify({'success':False,'error':'Please login first'})
    user = USERS[session['user']]
    if lid in user['saved']: user['saved'].remove(lid); saved=False
    else: user['saved'].append(lid); saved=True
    return jsonify({'success':True,'saved':saved})

@app.route('/dashboard')
def dashboard():
    if not session.get('user'): return redirect(url_for('login'))
    user  = USERS[session['user']]
    saved = [l for l in LISTINGS if l['id'] in user['saved']]
    return render_template('dashboard.html', user=user, saved=saved,
                           all_listings=LISTINGS, bundle=bundle)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        price = predict_price(request.form)
        return jsonify({'success':True,'price':f'ETB {price:,.0f}',
                        'price_usd':f'${price/57:,.0f}',
                        'low':f'ETB {price*0.92:,.0f}','high':f'ETB {price*1.08:,.0f}',
                        'raw':round(price,2)})
    except Exception as e:
        return jsonify({'success':False,'error':str(e)})

@app.route('/api/listings')
def api_listings():
    return jsonify(LISTINGS)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
