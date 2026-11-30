import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from scipy.optimize import brentq
from scipy.integrate import quad
from pathlib import Path

# =================================================================
# 0. Input parameters (Hs and Tp from Question 3 results)
# =================================================================
Hs = 2.54                # m, local significant wave height
Tp = 5.825               # s, peak wave period 
h_MSL = 7.0              # m
z_HW = 1.2               # m, relative to MSL
t_gravel = 0.5           # m
B = 6.0                  # m
z_crest = 3.0            # m, relative to MSL
slope = 0.01
f = 0.6
rho_w = 1025             # kg/m3
rho_c = 2500
rho_sand = 1800          # bulk density, assumed
wall = 0.30              # m
bottom = 0.50            # m
top = 0.30               # m
g = 9.81
# All forces and moments are per metre of breakwater length.
output = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()

# =================================================================
# 1. Geometry
# =================================================================
hs = h_MSL + z_HW
z_base = -h_MSL + t_gravel
h_prime = z_HW - z_base
d = h_prime
assert Hs > 0 and Tp > 0 and d > 0 and B > 2*wall

# =================================================================
# 2. Battjes and Groenendijk (2000): composite Weibull distribution
# =================================================================
Htr = (0.35 + 5.8*slope)*hs
k1, k2 = 2.0, 3.6

# Continuity at Htr determines the second scale from the first.
def scale2(H1):
    return Htr*(H1/Htr)**(k1/k2)

def survival(H, H1):
    H = np.asarray(H, dtype=float)
    exponent = np.where(H <= Htr, (H/H1)**k1, (H/scale2(H1))**k2)
    return np.exp(-exponent)

def quantile(p, H1):
    # p is exceedance probability, not CDF probability.
    a = -np.log(p)
    if a <= (Htr/H1)**k1:
        return H1*a**(1/k1)
    return scale2(H1)*a**(1/k2)

def significant_height(H1):
    q = quantile(1/3, H1)
    # Conditional mean of the highest one third of individual waves.
    # E[H | H > q] = q + 3*integral_q^infinity P(H > x) dx.
    if q < Htr:
        area = quad(lambda x: survival(x, H1), q, Htr)[0]
        area += quad(lambda x: survival(x, H1), Htr, np.inf)[0]
    else:
        area = quad(lambda x: survival(x, H1), q, np.inf)[0]
    return q + 3*area

lo, hi = Hs*0.01, Hs*2
while significant_height(hi) < Hs:
    hi *= 2
H1 = brentq(lambda a: significant_height(a)-Hs, lo, hi)
H2 = scale2(H1)
H_design = quantile(0.001, H1)
Hrms = np.sqrt(quad(lambda x: 2*x*survival(x,H1), 0,Htr)[0]
               + quad(lambda x: 2*x*survival(x,H1), Htr,np.inf)[0])

# =================================================================
# 3. Wave dispersion and Goda coefficients (lecture slide 35)
# =================================================================
hb = hs + 5*Hs*slope
omega = 2*np.pi/Tp
k = brentq(lambda k: g*k*np.tanh(k*hb)-omega**2, 1e-12,
           max(10*omega**2/g, 10*omega/np.sqrt(g*hb), 1.0))
L = 2*np.pi/k
alpha1 = 0.6 + 0.5*(2*k*hs/np.sinh(2*k*hs))**2
alpha2 = min((hb-d)/(3*hb)*(H_design/d)**2, 2*d/H_design)
alpha3 = 1 - h_prime/hs*(1-1/np.cosh(k*hs))

# =================================================================
# 4. Goda pressures (kPa), normal wave attack, lambda_i = 1
# =================================================================
eta = 1.5*H_design
p1 = (alpha1+alpha2)*rho_w*g*H_design/1000
p3 = alpha3*p1
pu = alpha1*alpha3*rho_w*g*H_design/1000

# =================================================================
# 5-7. Forces, moments, self-weight and stability
# =================================================================
def calculate(zc):
    hc = zc-z_HW
    hw = zc-z_base
    if hc <= 0 or hw <= bottom+top:
        raise ValueError('Invalid caisson geometry')
    p2 = max(0, 1-hc/eta)*p1
    heff = min(hc, eta)
    FH1 = (p1+p3)/2*h_prime
    FH2 = (p1+p2)/2*heff
    FH = FH1+FH2
    MH = h_prime**2*(2*p1+p3)/6 + FH2*h_prime + heff**2*(p1+2*p2)/6
    FU = pu*B/2
    MU = FU*2*B/3
    V_sand = (B-2*wall)*(hw-bottom-top)
    V_c = B*hw-V_sand
    W = g*(rho_c*V_c+rho_sand*V_sand)/1000
    FB = rho_w*g*B*h_prime/1000
    Ws = W-FB
    MW = Ws*B/2
    N = Ws-FU
    FR = f*max(N,0)
    SF_slide = FR/FH
    SF_over = (MW-MU)/MH  # lecture slide 16 convention
    return locals()

r = calculate(z_crest)

# =================================================================
# 8. Print results
# =================================================================
print('\nQUESTION 6 - VERTICAL BREAKWATER (per metre length)')
for name, value, unit in [
    ('Hs', Hs,'m'), ('Tp',Tp,'s'), ('Water depth',hs,'m'),
    ('Htr',Htr,'m'), ('Hrms',Hrms,'m'), ('H_design = H0.1%',H_design,'m'),
    ('hb',hb,'m'), ('L',L,'m'), ('alpha1',alpha1,''),('alpha2',alpha2,''),
    ('alpha3',alpha3,''), ('eta*',eta,'m'), ('p1',p1,'kPa'),
    ('p2',r['p2'],'kPa'), ('p3',p3,'kPa'),('pu',pu,'kPa'),
    *[(n,r[n],u) for n,u in [('FH','kN/m'),('FU','kN/m'),('MH','kNm/m'),
    ('MU','kNm/m'),('W','kN/m'),('FB','kN/m'),('Ws','kN/m'),('N','kN/m'),
    ('FR','kN/m'),('MW','kNm/m'),('SF_slide',''),('SF_over','')]]]:
    print(f'{name:25s} {value:10.3f} {unit}')
print('Sliding equilibrium:', 'PASS' if r['SF_slide'] >= 1.2 and r['N'] > 0 else 'FAIL')
print('Overturning equilibrium:', 'PASS' if r['SF_over'] >= 1.2 and r['N'] > 0 else 'FAIL')
print('Checks are against equilibrium only, not a prescribed design safety factor.')

# =================================================================
# 9. Cross-section and pressure distributions
# =================================================================
fig, ax = plt.subplots(figsize=(10, 8))


# Water
ax.axhspan(-h_MSL, z_HW, color='lightblue', alpha=.22)

# Seabed
ax.add_patch(Rectangle(
    (-3, -h_MSL-0.6), B+6, .6,
    facecolor='tan', edgecolor='gray'
))

# Gravel bed
ax.add_patch(Polygon(
    [(-.8, -h_MSL), (-.3, z_base),
     (B+.3, z_base), (B+.8, -h_MSL)],
    facecolor='lightgray', edgecolor='gray'
))

# Concrete caisson
ax.add_patch(Rectangle(
    (0, z_base), B, r['hw'],
    facecolor='gainsboro', edgecolor='black'
))

# Sand fill
ax.add_patch(Rectangle(
    (wall, z_base+bottom),
    B-2*wall, r['hw']-bottom-top,
    facecolor='wheat', edgecolor='gray'
))

ax.text(B/2, z_base + r['hw']*.65, 'Sand fill', ha='center')

ax.axhline(z_HW, color='steelblue', ls='--', label='High water +1.2 m')
ax.axhline(0, color='steelblue', ls=':', label='MSL')

# Pressure diagram scale in metres per kPa (visual only)
s = 2.0 / max(p1, pu)

# -------------------------------------------------
# Front pressure diagram
# -------------------------------------------------
zz = [z_base, z_HW, z_HW + r['heff']]
pp = [p3, p1, r['p2']]

x_front = [-s*p for p in pp]
y_front = zz

# Filled polygon
front_coords = list(zip(x_front, y_front)) + [(0, y_front[-1]), (0, y_front[0])]
front_patch = Polygon(
    front_coords,
    closed=True,
    facecolor='lightskyblue',
    edgecolor='blue',
    linewidth=1.8,
    alpha=.35
)
ax.add_patch(front_patch)

# Horizontal distributed pressure arrows
n_arrows_H = 12

z_arrows = np.linspace(zz[0] + 0.3, zz[-1] - 0.3, n_arrows_H)

for z in z_arrows:
    p_local = np.interp(z, zz, pp)

    ax.annotate(
        '',
        xy=(0, z),
        xytext=(-s * p_local, z),
        arrowprops=dict(
            arrowstyle='->',
            color='royalblue',
            lw=1.2,
            mutation_scale=12,
            shrinkA=0,
            shrinkB=0
        )
    )

# Labels
for p, z, name in zip(pp, zz, ['p3', 'p1', 'p2' if r['hc'] <= eta else 'p=0']):
    ax.annotate(
        f'{name}: {p:.1f} kPa',
        (-s*p, z),
        xytext=(-5, 5),
        textcoords='offset points',
        ha='right',
        color='navy'
    )

# -------------------------------------------------
# Uplift pressure diagram
# -------------------------------------------------
uplift_coords = [(0, z_base), (0, z_base - s*pu), (B, z_base)]
uplift_patch = Polygon(
    uplift_coords,
    closed=True,
    facecolor='lightskyblue',
    edgecolor='blue',
    linewidth=1.8,
    alpha=.35
)
ax.add_patch(uplift_patch)

# Vertical distributed pressure arrows
n_arrows_U = 10

x_arrows = np.linspace(0.2, B - 0.2, n_arrows_U)

for x in x_arrows:
    p_local = pu * (1 - x / B)

    ax.annotate(
        '',
        xy=(x, z_base),
        xytext=(x, z_base - s * p_local),
        arrowprops=dict(
            arrowstyle='->',
            color='royalblue',
            lw=1.2,
            mutation_scale=12,
            shrinkA=0,
            shrinkB=0
        )
    )

ax.text(.15, z_base - s*pu - .18, f'pu = {pu:.1f} kPa', va='top', color='navy')

# -------------------------------------------------
# Forces
# -------------------------------------------------
ax.annotate(
    '',
    (B/2, z_base + r['hw']*.36),
    (B/2, z_base + r['hw']*.56),
    arrowprops=dict(arrowstyle='->', color='firebrick', lw=2)
)
ax.text(B/2 + .15, z_base + r['hw']*.45, f"Ws = {r['Ws']:.1f} kN/m", color='firebrick')

zF = z_base + r['MH'] / r['FH']
ax.annotate(
    '',
    (.7, zF),
    (-1.1, zF),
    arrowprops=dict(arrowstyle='->', color='firebrick', lw=2)
)
ax.text(.5, zF -0.4, f"FH = {r['FH']:.1f} kN/m", color='firebrick', va='center')

ax.annotate(
    '',
    (B/3, z_base + .65),
    (B/3, z_base - 1.1),
    arrowprops=dict(arrowstyle='->', color='firebrick', lw=2)
)
ax.text(B/3 + .12, z_base + .8, f"FU = {r['FU']:.1f} kN/m", color='firebrick')



# Width dimension
ax.annotate('', (0, z_crest + .45), (B, z_crest + .45), arrowprops=dict(arrowstyle='<->'))
ax.text(B/2, z_crest + .55, f'B = {B:.1f} m', ha='center')

ax.set(
    xlim=(-4.5, B + 2),
    ylim=(min(-8.3, z_base - s*pu - .8), z_crest + 1.3),
    xlabel='Horizontal distance [m]',
    ylabel='Elevation relative to MSL [m]',
    title='Vertical breakwater: wave-induced design pressures'
)

ax.set_aspect('equal')
ax.legend(loc='lower left')
fig.tight_layout()
fig.savefig(output / 'Q6_pressure_distribution.png', dpi=250)

# =================================================================
# 10. Crest elevation sensitivity and wave-height distribution
# =================================================================
crests=np.linspace(2,4,101)
results=[calculate(z) for z in crests]
fig2, ax2=plt.subplots(figsize=(8,4.5))
ax2.plot(crests,[a['SF_slide'] for a in results],label='Sliding')
ax2.plot(crests,[a['SF_over'] for a in results],label='Overturning')
ax2.axhline(1,color='black',ls='--',label='Equilibrium limit')
ax2.axvline(z_crest,color='gray',ls=':',label='Selected crest')
ax2.set(xlabel='Crest elevation relative to MSL [m]',ylabel='Safety factor',title='Sensitivity to crest elevation')
ax2.grid(alpha=.25); ax2.legend(); fig2.tight_layout()
fig2.savefig(output/'Q6_crest_sensitivity.png',dpi=250)
fig3, ax3=plt.subplots(figsize=(8,4.5))
H=np.linspace(0,max(2.1*Hs,H_design*1.1),400)
ax3.semilogy(H,survival(H,H1),label='Battjes and Groenendijk')
ax3.semilogy(H,np.exp(-2*(H/Hs)**2),'--',label='Rayleigh (approx.)')
ax3.axvline(Htr,color='gray',ls=':',label='Transition height')
ax3.plot(H_design,.001,'o',label='H0.1%')
ax3.set(xlabel='Individual wave height [m]',ylabel='Exceedance probability',ylim=(1e-5,1),title='Individual wave height distribution')
ax3.grid(alpha=.25); ax3.legend(); fig3.tight_layout()
fig3.savefig(output/'Q6_wave_distribution.png',dpi=250)
plt.show()
