"""Carbohydrate glycosidic-linkage perception and CHI torsional energies.

Implements the CHI energy functions for:
- Vina-Carb (Nivedha et al., J. Chem. Theory Comput. 12:892-901, 2016)
  with BFMP ring conformation classification (Makeneni et al., JCIM 54:2744, 2014).
- GlycoTorch-Vina (Boittier et al., J. Chem. Inf. Model. 60:6328-6341, 2020)
  with Cremer-Pople ring puckering classification for GAG linkages.
"""

from dataclasses import dataclass
import math

import numpy as np


_DEG = 57.2957795
_UNSET = -1

# BFMP 6-ring plane tables (ring atom order: C1, C2, C3, C4, C5, O5 = 0..5).
_BFMP_PLANES = (
    (0, 1, 2, 3), (0, 1, 2, 4), (0, 1, 2, 5), (0, 1, 3, 4), (0, 1, 3, 5),
    (0, 1, 4, 5), (0, 2, 3, 4), (0, 2, 3, 5), (0, 2, 4, 5), (0, 3, 4, 5),
    (1, 2, 3, 4), (1, 2, 3, 5), (1, 2, 4, 5), (1, 3, 4, 5), (2, 3, 4, 5),
)
_BFMP_OTHERS = tuple(tuple(sorted(set(range(6)) - set(p), reverse=True)) for p in _BFMP_PLANES)
_BFMP_KIND = "qtqdtqtdtqqtdtq"
_BFMP_CHAIR = frozenset({(1, 2, 4, 5), (0, 2, 3, 5), (0, 1, 3, 4)})
_BFMP_ENVELOPE = (
    ((0, 3), (1, 2), (4, 5)), ((1, 4), (2, 3), (5, 0)), ((2, 5), (3, 4), (0, 1)),
    ((0, 3), (4, 5), (1, 2)), ((1, 4), (5, 0), (2, 3)), ((2, 5), (0, 1), (3, 4)),
)
_D_4C1 = ("2d5", "4d1", "6d3")
_D_1C4 = ("5d2", "1d4", "3d6")

# Vina-Carb fitted Gaussian-sum parameters:
# order: 0=phi_alpha, 1=phi_beta, 2=psi_2A3E, 3=psi_2E3A, 4=psi_6A, 5=psi_6E
VINACARB_FUNCTIONS = (
    # phi_alpha (8 terms, offset 0.0)
    (0.0, (
        (2.97696467271672, -199.494365163839, 677.808323900125),
        (102.253303636096, 170.599580473404, 1696.78443699429),
        (10.7448005875571, -105.313553566706, 4724.58364072706),
        (3.67344580413578, 6.20116671874232, 1347.72056251564),
        (2.06094652655659, 91.6553021324274, 1500.02002601097),
        (6.19388683252667, -22.9786969888816, 2122.27783139301),
        (-2.11153017593601, 83.6019123356148, 1254.13371108961),
        (-98.0013005657107, 170.012289132741, 1598.73272567307),
    )),
    # phi_beta (7 terms, offset -2.1283)
    (-2.1283, (
        (450.540038600828, -330.769995527134, 4449.7622241787),
        (23.7118506901333, 304.624980492529, 8375.1929028027),
        (5.93533323829663, -152.080139620062, 6049.77220005964),
        (22.467372096061, -23.5159916173247, 606.89715970453),
        (10.0360057033439, 120.962836525241, 4037.89330459304),
        (-18.1406478565247, -24.2677756921736, 543.050986049266),
        (5.88226333077368, 19.6321032903376, 897.92664572344),
    )),
    # psi_2A3E (6 terms, offset -0.125645118474882)
    (-0.125645118474882, (
        (4.62366277694845, 5.045583934308, 5005.75236060956),
        (4.61387450239844, 362.487847702007, 2090.63190217702),
        (4.94191727813274, 121.202321824468, 2093.75214491931),
        (0.402901504292045, 241.428583877882, 456.828754790442),
        (0.798876573705798, 68.425080241155, 678.807178379645),
        (0.222992242737354, 192.925748017071, 347.244734136509),
    )),
    # psi_2E3A (6 terms, offset 1.0219924486158)
    (1.0219924486158, (
        (4.46811874171788, 1e-30, 1279.58772056199),
        (4.38204018882823, 357.770654336205, 6050.14162479438),
        (284.944948778136, 146.644068129462, 1551.75673776163),
        (4.76134025362478, 220.683118921686, 5892.94143218231),
        (-169.197666368856, 147.370828680332, 1742.47541063603),
        (-118.440552792375, 146.05660843428, 1359.82873591396),
    )),
    # psi_6A (8 terms, offset 0.0)
    (0.0, (
        (67.9431348410598, -59.5393395706705, 993.323581145538),
        (6.13421142432396, 10.4786088782815, 945.770771330812),
        (3.27628727235978, 54.2960678151208, 851.528141801851),
        (0.727486729062442, 131.067737803489, 1037.41211378392),
        (2.57362265878937, 245.102891425541, 2012.99451568206),
        (5.75995973448166, 359.999988549478, 1153.3974275673),
        (3.47492643928157, 321.677942414686, 2080.97053159226),
        (-0.741000462200939, 199.106903524814, 522.180434119001),
    )),
    # psi_6E (9 terms, offset 0.0)
    (0.0, (
        (7.24858655753829, 3.60600554520403, 2459.23916629141),
        (1.9, 96.5930821702371, 2683.88656516991),
        (0.741022592342903, 141.663521919709, 1150.04756181103),
        (0.2, 162.0, 400.0),
        (0.287090039932611, 228.171314273305, 272.201363844744),
        (1.22591971967808, 292.206221787048, 1134.52455512381),
        (7.41063235334191, 369.867701147817, 3499.15994772992),
        (-0.61489499584011, 271.319024293053, 532.437194483944),
        (-0.35, 183.0, 100.0),
    )),
)

# GlycoTorch-Vina 8 GAG linkage conditions: (ring1, ring2, anomer, ae, link)
_GLYCOTORCH_TYPES = (
    (3, 1, None, 1, 4),  # 0: 2SO_1_e4_D
    (1, 3, 0, None, 4),  # 1: D_a1_4_2SO
    (2, 1, 0, 1, 4),     # 2: L_a1_e4_D
    (1, 1, 0, 0, 4),     # 3: D_1a_4a_L
    (1, 2, 0, 0, 4),     # 4: 4c1_a1_a4_4c1
    (1, 1, 0, 1, 4),     # 5: D_1a_4e_D
    (1, 1, 1, 1, 3),     # 6: 4c1_b1_e3_4c1
    (1, 1, 1, 1, 4),     # 7: 4c1_b1_4e_4c1
)

# 16 functions = 8 linkage types x (PHI, PSI), each (offset, 6 x (H, c, W)).
GLYCOTORCH_FUNCTIONS = (
    # 0: 2SO_1_e4_D PHI, PSI
    (-0.1825025459044995, (
        (5.786777580670103, 8.098053634973736, 2753.762333064837),
        (0.0692225771338087, 50.54256915660346, 1.286409230273317),
        (6.978641980587078, 124.41278474401206, 2409.184064806489),
        (3.597194410920904, 223.48379033777172, 1746.525191256936),
        (0.19777, 308.199, 0.193),
        (6.085244874134106, 351.8947071668183, 722.1639073471689),
    )),
    (-16.693959181375092, (
        (8.019537710608343, 383.86770723671754, 2387.4605344012803),
        (1.216382562005517, 305.04588383448555, 257.82606527854284),
        (2.722194683228984, 241.28934856135479, 776.8745577974178),
        (42.14778365674114, 120.36692451589816, 61555.268006440805),
        (-25.422232138174447, 120.7324344588033, 26011.697262069363),
        (1.80427851774316, 16.063164970872908, 464.7467294296705),
    )),
    # 1: D_a1_4_2SO PHI, PSI
    (-3.395438989191497, (
        (0.3450390445195492, 57.45142589589642, 0.0747965048292564),
        (8.697213710419703, 8.651693443223726, 679.4560286054373),
        (6.339043402359135, 137.77272619896945, 9446.378040663907),
        (8.031741232107448, 249.21854636397202, 3234.569762850727),
        (0.19777, 308.199, 0.193),
        (12.625300327157005, 340.33938218492875, 3773.1283100984333),
    )),
    (0.17786286458437578, (
        (4.570100382283367, 356.3675419981772, 3108.2162452970033),
        (5.66148431827418, 245.41571065014838, 1135.763693493447),
        (1.7801170200205705, 194.66509301713498, 953.3800952854571),
        (0.8586129122785483, 119.92145727944653, 350.9937123822785),
        (-4.7463375255587845, 44.42923649511447, 1314.7661431717395),
        (6.226815781718102, 18.31199814660554, 3292.4355467745763),
    )),
    # 2: L_a1_e4_D PHI, PSI
    (-17.451344303294235, (
        (23.54467183231146, 3.101653157102172, 10747.501233162136),
        (5.5624733476479875, 122.7312170350182, 1392.8872748293793),
        (1.6450541648979669, 84.85970146987677, 608.5208816357399),
        (20.038740568716328, 224.73126957667859, 22924.160009328298),
        (1.7874663246155262, 311.05107368659344, 421.99704638573763),
        (14.636252374665752, 358.39168308885394, 1034.6179750088427),
    )),
    (0.06861271651873228, (
        (3.6955570148634247, 369.46537470125816, 1548.5935427972654),
        (4.624081495583906, 241.42041813120954, 1202.9002490013213),
        (2.039021838658495, 303.28895178286297, 516.8418275441966),
        (0.1674834228601522, 175.36883993449143, 157.64400609297311),
        (0.0, 1111130.0, 240.0),
        (5.016974385463165, -18.711532269998635, 3622.7941902190473),
    )),
    # 3: D_1a_4a_L PHI, PSI
    (-0.5932417909342516, (
        (9.37203699768221, 344.57031029995034, 2750.8289483663866),
        (8.301128794832048, 249.3864719401834, 3399.648751409178),
        (1.4564474127773772, 163.78107114740905, 287.2909802408595),
        (2.9115250646783957, 126.03817698047261, 2072.2270141814433),
        (1.4737122037406605, -6.110671494414014, 36.59832904794991),
        (8.319739058974337, -2.561229255292376, 967.1814252591313),
    )),
    (0.03621406473619319, (
        (5.9566653946488115, 360.05386377091054, 1364.4958097656474),
        (1.1015697071351425, 285.0935619302083, 98.95497697373801),
        (0.5746961345117937, 236.41595398513567, 254.922458957485),
        (122.90440959009497, 82.14180300730007, 1321.6671105443766),
        (-118.45031115396628, 82.43335266616559, 1240.5252645104322),
        (5.6577927407352515, -1.647605853768977, 934.9490550492618),
    )),
    # 4: 4c1_a1_a4_4c1 PHI, PSI
    (-0.517144644722223, (
        (8.213310858271715, 1.7926839120684337, 685.7760273077516),
        (3.424147301470867, 167.97938352461418, 6345.179358727855),
        (2.3308281689995907, 223.96628886097704, 384.85804096851575),
        (4.342590805679991, 254.69068660284958, 997.6182265864005),
        (6.259114236778761, 385.71920833167917, 3549.379825272741),
        (7.204675417979718, 320.03355291356485, 3561.134654167791),
    )),
    (-9.773067022827103, (
        (13.433061603095672, 358.04032820712564, 1899.9279688158113),
        (5.153902426438827, 219.89360995507965, 651.7478613731439),
        (1.2638987524232488, 170.2904437999118, 255.36078483124095),
        (11.207992262948215, 278.90442759582993, 3198.2494512721973),
        (10.171193644255442, 113.01192337605896, 22269.652012576058),
        (11.284460571322642, -18.487675003024336, 2213.197553004574),
    )),
    # 5: D_1a_4e_D PHI, PSI
    (-12.126766045396995, (
        (26.48598964858855, 4.950119263168551, 3212.688930413348),
        (7.300934499492486, 93.12649880200293, 554.2866685739236),
        (8.96676221440636, 219.64086513698314, 1573.7807694319702),
        (12.98986507897573, 138.00845917160382, 1781.9041278501127),
        (16.483073571802358, 258.8171675661575, 10364.538380243057),
        (19.70805003709569, 378.51995258335813, 13848.946920885712),
    )),
    (0.1417511839092434, (
        (4.09265099150287, 351.9714268628975, 1724.5959574089472),
        (2.621655174513126, 290.45969096750423, 421.6533854297553),
        (4.640325917581854, 234.32061557680996, 1326.1751571713291),
        (0.4457268909330672, 111.4466532726789, 200.07948278160242),
        (-0.11760639592959019, 55.67460927258712, 50.20256226194887),
        (3.7512382121717853, 0.013650083413456497, 913.5402625684743),
    )),
    # 6: 4c1_b1_e3_4c1 PHI, PSI
    (-0.9578256943922852, (
        (8.303556372099342, 370.59424813579983, 2185.808511458602),
        (0.754872132601317, 277.54500502420234, 0.023572324447474813),
        (3.178974516691342, 201.9456947902523, 4735.554393725815),
        (3.4069171086209287, 122.42666554070702, 1267.2516052994272),
        (-4.6711787805201395, 57.42953599364581, 1509.3706369056954),
        (8.566036416750155, 25.461901003596214, 7611.673511125467),
    )),
    (-3.5482496963047905, (
        (3.319450800870311, 365.790884299536, 884.6027313809342),
        (4.303944465040149, 348.0560758940835, 14003.024045192471),
        (3.1373008553934603, 202.87813722153138, 3547.959269697899),
        (4.570763305881191, 135.83845468513903, 878.4736701774258),
        (-4.650600792420828, 45.6199669046581, 798.9084188265219),
        (9.797945595236888, 38.20722967146416, 5681.857090796186),
    )),
    # 7: 4c1_b1_4e_4c1 PHI, PSI
    (-4.981570684131585, (
        (10.885773343319286, 0.9956854641367685, 3977.4783130385804),
        (7.055785137441634, 114.76501291714945, 1989.6810391305673),
        (7.204521129251005, 206.101614559824, 8851.693394883163),
        (0.36275700355557083, 242.965495689631, 342.8908827713568),
        (10.414274535817524, 357.1874047672286, 2567.312271447906),
        (2830.202947251256, -547.731940387011, 6025.98094401193),
    )),
    (0.07392441201750177, (
        (3.5980413744858244, 13.55323354615593, 901.9166343757295),
        (0.792810174018804, 85.85878398756877, 783.0835671349489),
        (0.7044334508732699, 180.29318178248704, 230.63353516594464),
        (4.462261467126196, 241.84980098803095, 1312.0073428020658),
        (2.1907865233843125, 308.9594096592764, 338.48537457054715),
        (3.040046094678087, 357.6415049427966, 1050.8466277879143),
    )),
)


@dataclass(frozen=True)
class ChiData:
    """Packed glycosidic CHI terms for one ligand and one carbohydrate scorer."""

    scoring: str
    # Shape (n_terms, 8) int32: (a, b, c, d, fn_idx, neg_sign, map_360, kind)
    # kind: 0 = Gaussian sum, 1 = Vina-Carb omega_6A, 2 = Vina-Carb omega_6E
    terms: np.ndarray


def _dihedral_rad(a, b, c, d):
    b1, b2, b3 = b - a, c - b, d - c
    return math.atan2(
        float(np.dot(b1 * float(np.linalg.norm(b2)), np.cross(b2, b3))),
        float(np.dot(np.cross(b1, b2), np.cross(b2, b3))),
    )


def _torsion_deg(a, b, c, d):
    ab, bc, cd = b - a, c - b, d - c
    n1, n2 = np.cross(ab, bc), np.cross(bc, cd)
    return math.atan2(
        float(np.linalg.norm(bc)) * float(np.dot(ab, n2)),
        float(np.dot(n1, n2)),
    ) * _DEG


def _mean_plane(points):
    p = np.asarray(points, dtype=np.float64)
    j = np.arange(len(p), dtype=np.float64)
    angles = 2.0 * math.pi * j / len(p)
    r1 = (p * np.sin(angles)[:, None]).sum(axis=0)
    r2 = (p * np.cos(angles)[:, None]).sum(axis=0)
    n = np.cross(r1, r2)
    norm = float(np.linalg.norm(n))
    if norm == 0.0:
        return np.zeros(3, dtype=np.float64), 0.0
    n /= norm
    return n, -float(np.dot(n, p.mean(axis=0)))


def _bfmp_ring(ring):
    """Classify a 6-ring (C1, C2, C3, C4, C5, O5) as 1 (4C1), 2 (1C4), or 0."""
    r = [np.asarray(x, dtype=np.float64) for x in ring]
    flat = []
    for p in _BFMP_PLANES:
        q = [r[i] for i in p]
        flat.append(sum(abs(_dihedral_rad(*(q[k:] + q[:k]))) for k in range(4)) / 4.0 * (180.0 / math.pi))
    best = [i for i in range(15) if -10.0 <= flat[i] <= 10.0]
    planes = [best[j] for v in sorted(flat[i] for i in best)
              for j in range(len(best)) if flat[best[j]] == v]
    six = [math.degrees(_dihedral_rad(*(r[(s + k) % 6] for k in range(4)))) for s in range(6)]
    envelope = any(
        all(abs(abs(six[a]) - abs(six[b])) <= lim for (a, b), lim in zip(rot, (6.0, 5.0, 9.0)))
        for rot in _BFMP_ENVELOPE
    )
    if envelope and any(abs(six[i]) <= 12.0 and abs(six[(i + 1) % 6]) <= 12.0 for i in range(6)):
        return 0
    if not best:
        return 0

    def dist(k, atom):
        n, d = _mean_plane([r[i] for i in _BFMP_PLANES[k]])
        return float(np.dot(n, r[atom])) + d

    ring_conf = 0
    if len(planes) >= 3 and all(_BFMP_PLANES[k] in _BFMP_CHAIR for k in planes[:3]):
        d4, d1 = dist(12, 3), dist(12, 0)
        ring_conf = 2 if d4 < 0.0 < d1 else 1 if d4 > 0.0 > d1 else 0
    n_4c1 = n_1c4 = 0
    out = ""
    for k in planes[:len(best)]:
        a, b = _BFMP_OTHERS[k]
        da, db = dist(k, a), dist(k, b)
        c = _BFMP_KIND[k]
        if da < 0.0 < db:
            out = f"{b + 1}{c}{a + 1}"
        elif da > 0.0 > db:
            out = f"{a + 1}{c}{b + 1}"
        elif da > 0.0 and db > 0.0:
            out = f"{a + 1}{b + 1}{c}"
        elif da < 0.0 and db < 0.0:
            out = f"{c}{a + 1}{b + 1}"
        n_4c1 += any(s in out for s in _D_4C1)
        n_1c4 += any(s in out for s in _D_1C4)
    if ring_conf == 0 and n_1c4 >= 2:
        return 2
    if ring_conf == 0 and n_4c1 >= 2:
        return 1
    return ring_conf


def _cremer_pople_ring(ring):
    """Classify a 6-ring (O5, C1, C2, C3, C4, C5) as 1 (4C1), 2 (1C4), 3 (2SO), or 0."""
    r = np.asarray(ring, dtype=np.float64)
    j = np.arange(6, dtype=np.float64)
    r1 = (r * np.sin(2.0 * math.pi * j / 6.0)[:, None]).sum(axis=0)
    r2 = (r * np.cos(2.0 * math.pi * j / 6.0)[:, None]).sum(axis=0)
    n = np.cross(r1, r2)
    norm = float(np.linalg.norm(n))
    if norm == 0.0:
        return 0
    n /= norm
    z = (r - r.mean(axis=0)) @ n
    m = float((z * np.cos(4.0 * math.pi * j / 6.0)).sum()) / math.sqrt(3.0)
    nn = -float((z * np.sin(4.0 * math.pi * j / 6.0)).sum()) / math.sqrt(3.0)
    q3 = float((z * (-1.0) ** j).sum()) / math.sqrt(6.0)
    big_q = math.sqrt(m * m + nn * nn + q3 * q3)
    if big_q == 0.0:
        return 0
    phi = math.degrees(math.atan2(nn, m)) % 360.0
    theta = math.degrees(math.acos(max(-1.0, min(1.0, q3 / big_q))))
    if theta < 40.0:
        return 1
    if theta > 140.0:
        return 2
    if 67.5 < theta < 112.5 and 130.0 < phi < 170.0:
        return 3
    return 0


def _pdbqt_records(ligand):
    """Extract per-atom (resname, resnum, atomname, xyz64) and branch index pairs."""
    atoms = []
    for idx in ligand.atom_lines:
        line = ligand.lines[idx]
        name = line[13:16]
        if " " in name:
            name = name.replace(" ", "", 1)
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
        atoms.append((line[17:20], line[23:27], name, xyz))
    axes = getattr(ligand, "axes", None)
    if axes is not None:
        branches = [(int(a), int(b)) for a, b in axes]
    else:
        branches = []
        for line in ligand.lines:
            if line.startswith("BRANCH"):
                tokens = line.split()
                if len(tokens) >= 3:
                    a, b = int(tokens[1]) - 1, int(tokens[2]) - 1
                    if 0 <= a < len(atoms) and 0 <= b < len(atoms):
                        branches.append((a, b))
    return atoms, branches


def perceive_vinacarb(ligand):
    """Perceive Vina-Carb glycosidic CHI terms from a parsed PDBQT ligand."""
    atoms, branches = _pdbqt_records(ligand)
    xyz = lambda i: atoms[i][3]
    terms = []
    for i1, i2 in branches:
        a1, a2 = atoms[i1], atoms[i2]
        if a1[1] == a2[1] or {a1[0], a2[0]} & {"OME", "ROH"}:
            continue
        f = dict.fromkeys((
            "S1_O5", "S1_C1", "S1_C2", "S1_C3", "S1_C4", "S1_C5",
            "Ox", "Cx", "Cxm1",
            "S2_O5", "S2_C1", "S2_C2", "S2_C3", "S2_C4", "S2_C5", "S2_O4",
        ), None)
        link = 0
        has_c1 = has_ox = False
        for idx in (i1, i2):
            res, name = atoms[idx][1], atoms[idx][2]
            same = [i for i, a in enumerate(atoms) if a[1] == res]
            if name == "C1":
                has_c1 = True
                f["S1_C1"] = idx
                for i in same:
                    if atoms[i][2] in ("C2", "O5", "C5", "C4", "C3"):
                        f["S1_" + atoms[i][2]] = i
            elif name and name[0] == "O":
                has_ox = True
                f["Ox"] = idx
                for i in same:
                    n = atoms[i][2]
                    if n and n[0] == "C" and n[1:2] == name[1:2]:
                        f["Cx"] = i
                        link = {"2": 2, "3": 3, "4": 4, "6": 6}.get(n[1:2], link)
                    if n in ("C2", "C5", "C1"):
                        f["S2_" + n] = i
                if f["Cx"] is not None:
                    before = [
                        (np.float32(np.linalg.norm(xyz(i) - xyz(f["Cx"]))), i)
                        for i in same
                        if atoms[i][2] and atoms[i][2][0] == "C" and atoms[i][2] < atoms[f["Cx"]][2]
                    ]
                    before = [(d, i) for d, i in before if d < 100.0]
                    if before:
                        f["Cxm1"] = min(before)[1]
                for i in same:
                    if atoms[i][2] in ("O5", "O4", "C4", "C3"):
                        f["S2_" + atoms[i][2]] = i
        if not (has_c1 and has_ox):
            continue
        ring1_keys = ("S1_C1", "S1_C2", "S1_C3", "S1_C4", "S1_C5", "S1_O5")
        ring2_keys = ("S2_C1", "S2_C2", "S2_C3", "S2_C4", "S2_C5", "S2_O5")
        ring1 = _bfmp_ring([xyz(f[k]) for k in ring1_keys]) if all(f[k] is not None for k in ring1_keys) else 0
        ring2 = _bfmp_ring([xyz(f[k]) for k in ring2_keys]) if all(f[k] is not None for k in ring2_keys) else 0
        if ring1 and f["Cx"] is not None:
            ab_t = _torsion_deg(xyz(f["S1_C5"]), xyz(f["S1_O5"]), xyz(f["S1_C1"]), xyz(f["Ox"]))
            anomer = 0 if 40.0 < abs(ab_t) < 80.0 else 1 if 160.0 < abs(ab_t) < 200.0 else _UNSET
            fn = 0 if anomer == 0 else 1  # phi_alpha or phi_beta
            neg_sign = 0 if ring1 == 1 else 1
            terms.append((f["S1_O5"], f["S1_C1"], f["Ox"], f["Cx"], fn, neg_sign, 0, 0))
        if ring2 and f["Cx"] is not None and f["Cxm1"] is not None:
            v1 = xyz(f["Ox"]) - xyz(f["Cx"])
            v2 = xyz(f["S2_O5"]) - xyz(f["Cx"])
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            ae_angle = (math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2)) / (n1 * n2)))))
                        if n1 > 0.0 and n2 > 0.0 else 0.0)
            ae = 0 if 80.0 < ae_angle < 120.0 else 1 if 130.0 < ae_angle < 170.0 else 0
            neg_sign = 0 if ring2 == 1 else 1
            if link in (2, 4, 3):
                axial_fn, eq_fn = (2, 3) if link != 3 else (3, 2)
                fn = axial_fn if ae == 0 else eq_fn
                terms.append((f["S1_C1"], f["Ox"], f["Cx"], f["Cxm1"], fn, neg_sign, 1, 0))
            elif link == 6 and f["S2_O4"] is not None:
                om_t = _torsion_deg(xyz(f["S2_O4"]), xyz(f["S2_C4"]), xyz(f["S2_C3"]), xyz(f["S2_C5"]))
                six_ae = 1 if om_t > 0.0 else 0 if om_t < 0.0 else _UNSET
                if six_ae in (0, 1):
                    psi_fn = 4 if six_ae == 0 else 5
                    om_kind = 1 if six_ae == 0 else 2
                    terms.append((f["S1_C1"], f["Ox"], f["Cx"], f["Cxm1"], psi_fn, 0, 1, 0))
                    terms.append((f["Ox"], f["Cx"], f["Cxm1"], f["S2_O5"], 0, 0, 1, om_kind))
    arr = np.asarray(terms, dtype=np.int32).reshape(-1, 8)
    return ChiData("vina_carb", arr)


def perceive_glycotorch(ligand):
    """Perceive GlycoTorch-Vina GAG linkage CHI terms from a parsed PDBQT ligand."""
    atoms, branches = _pdbqt_records(ligand)
    xyz = lambda i: atoms[i][3]
    terms = []
    for i1, i2 in branches:
        a1, a2 = atoms[i1], atoms[i2]
        if a1[1] == a2[1] or {a1[0], a2[0]} & {"OME", "ROH"}:
            continue
        s1 = s2 = None
        for idx in (i1, i2):
            res, name = atoms[idx][1], atoms[idx][2]
            named = {a[2]: i for i, a in enumerate(atoms) if a[1] == res}
            if name == "C1":
                s1 = (idx, named)
            elif name and name[0] == "O":
                cxs = [i for i, a in enumerate(atoms)
                       if a[1] == res and a[2] and a[2][0] == "C" and a[2][1:2] == name[1:2]]
                s2 = (idx, cxs[-1] if cxs else 0, bool(cxs), named)
        if s1 is None or s2 is None:
            continue
        c1, n1 = s1
        ox, cx, cx_found, n2 = s2
        if (not all(k in n1 for k in ("C2", "C3", "C4", "C5", "O5")) or
                not all(k in n2 for k in ("C1", "C2", "C3", "C4", "C5", "O5"))):
            continue
        res2 = atoms[ox][1]
        before = [
            (np.float32(np.linalg.norm(xyz(i) - xyz(cx))), i)
            for i, a in enumerate(atoms)
            if a[1] == res2 and a[2] and a[2][0] == "C" and a[2] < atoms[cx][2]
        ]
        before = [(d, i) for d, i in before if d < 100.0]
        cxm1 = min(before)[1] if before else 0
        r1 = _cremer_pople_ring([xyz(n1["O5"]), xyz(c1), xyz(n1["C2"]),
                                 xyz(n1["C3"]), xyz(n1["C4"]), xyz(n1["C5"])])
        r2 = _cremer_pople_ring([xyz(n2["O5"]), xyz(n2["C1"]), xyz(n2["C2"]),
                                 xyz(n2["C3"]), xyz(n2["C4"]), xyz(n2["C5"])])
        ab_angle = _torsion_deg(xyz(n1["C5"]), xyz(n1["O5"]), xyz(c1), xyz(ox))
        ab = 0 if 40.0 < abs(ab_angle) < 80.0 else 1 if 160.0 < abs(ab_angle) < 200.0 else -1
        v1 = xyz(cx) - xyz(ox)
        v2 = xyz(cx) - xyz(n2["O5"])
        nv1, nv2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        ae_angle = (math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2)) / (nv1 * nv2)))))
                    if nv1 > 0.0 and nv2 > 0.0 else 0.0)
        ae = 0 if 80.0 < ae_angle < 120.0 else 1 if 130.0 < ae_angle < 170.0 else 0
        link = {"2": 2, "3": 3, "4": 4, "6": 6}.get(atoms[cx][2][1:2], 0) if cx_found else 0
        for type_idx, cond in enumerate(_GLYCOTORCH_TYPES):
            if all(want is None or got == want for want, got in zip(cond, (r1, r2, ab, ae, link))):
                o5 = n1["O5"]
                terms.append((o5, c1, ox, cx, 2 * type_idx, 0, 1, 0))
                terms.append((c1, ox, cx, cxm1, 2 * type_idx + 1, 0, 1, 0))
                break
    arr = np.asarray(terms, dtype=np.int32).reshape(-1, 8)
    return ChiData("glycotorch", arr)


def perceive_chi(ligand, scoring):
    """Perceive CHI terms for either 'vina_carb' or 'glycotorch'."""
    if scoring == "vina_carb":
        return perceive_vinacarb(ligand)
    if scoring == "glycotorch":
        return perceive_glycotorch(ligand)
    raise ValueError(f"Unknown carbohydrate scoring function {scoring!r}")


def evaluate_chi(coords, chi_data, *, coeff=1.0, cutoff=0.0):
    """Evaluate exact CHI energy (kcal/mol) for coordinates of shape (N, 3)."""
    if coeff == 0.0 or len(chi_data.terms) == 0:
        return 0.0
    xyz = np.asarray(coords, dtype=np.float64)
    funcs = VINACARB_FUNCTIONS if chi_data.scoring == "vina_carb" else GLYCOTORCH_FUNCTIONS
    total = 0.0
    for a, b, c, d, fn_idx, neg_sign, map_360, kind in chi_data.terms:
        angle = _torsion_deg(xyz[a], xyz[b], xyz[c], xyz[d])
        if kind == 0:
            x = -angle if neg_sign else angle
            if map_360 and x < 0.0:
                x += 360.0
            off, gaussians = funcs[fn_idx]
            val = off + sum(h * math.exp(-((x - ctr) ** 2) / w) for h, ctr, w in gaussians)
        else:
            x = angle + 360.0 if angle < 0.0 else angle
            b0, b1, b2 = (0.21, 1.39, 0.0) if kind == 2 else (0.0, 0.3, 1.0)
            if x < 120.0:
                val = 0.0025 * (x - 60.0) ** 2 + b0
            elif x < 240.0:
                val = 0.0025 * (x - 180.0) ** 2 + b1
            else:
                val = 0.0025 * (x - 300.0) ** 2 + b2
        if val > cutoff:
            total += val
    return total * coeff
