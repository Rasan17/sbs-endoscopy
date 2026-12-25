"""Public 3D Slicer sample scans. Coordinates are LPS mm (x+ = patient's left, y+ = back, z+ = up).
Vessel and nerve lines were traced by Claude from MRI and are NOT expert-verified."""
# optic nerves: orbit from T2, canal from CT (trace_canal.py), chiasm from T1. Expect 2-3 mm uncertainty.
_onR=[(-39,-79,-12),(-36.5,-74,-12),(-28,-61,-11),(-26.2,-56.6,-10.8),(-23.6,-52.4,-10.3),(-19.8,-48.2,-8),(-16.3,-44,-5.8),(-12.8,-39.5,-6.2),(-7.5,-34,-6.3)]
_onL=[(25,-79,-12),(22.5,-74,-12),(13.5,-61,-11),(11.7,-56.6,-10.8),(9.8,-52.4,-10.3),(6,-48.2,-8.8),(0.9,-44,-5.8),(-2.4,-39.5,-6.2),(-7.5,-34,-6.3)]
HEAD=dict(air=-300,ct='head_ct.nii.gz', mr='head_mr.nii.gz', tubes={
 'Right ICA':dict(r=2.4,c=(.85,.08,.08),p=[(-40,-14.5,-46),(-39,-14,-40),(-38.5,-14.3,-37),(-37.5,-15.8,-32.6),(-33.5,-19.3,-30.1),(-29.3,-22.1,-28.1),(-25.1,-23.5,-26.7),(-19.5,-25.6,-23.5),(-18.7,-26,-22),(-17,-27.5,-18),(-17,-28,-15),(-17.5,-35,-14),(-22,-42.5,-13.5),(-21,-44,-10.5),(-19,-41,-8),(-21.7,-35,-4),(-24,-33,0)]),
 'Left ICA':dict(r=2.4,c=(.85,.08,.08),p=[(20.5,-14,-46),(21,-13,-40),(20.2,-14,-36),(16.6,-16.8,-34.5),(13,-21,-30.4),(8.8,-24,-26.2),(6.2,-25.4,-23.5),(5.5,-26,-22),(4,-27,-18),(2.5,-28,-15),(2,-35,-14),(7.5,-42.5,-13.5),(6,-44,-10.5),(4,-41,-8),(6.7,-32,-4),(6,-31,0)]),
 'Basilar artery':dict(r=1.7,c=(1,.35,.1),p=[(-7,-10,-34),(-7,-14.8,-28),(-7.8,-16.8,-22),(-8,-17.8,-18),(-7.5,-18.5,-14),(-7.5,-19,-10),(-8,-19.5,-7),(-8,-20,-4)]),
 'Right optic nerve':dict(r=2.0,c=(1,.85,.1),p=_onR),
 'Left optic nerve':dict(r=2.0,c=(1,.85,.1),p=_onL)},
 blobs={'Sella: CSF (partly empty sella)':dict(at=(-8,-34,-12.6),r=(6.5,5.5,3.2),c=(.35,.65,.95)),
        'Pituitary (flattened)':dict(at=(-8,-34,-17),r=(6.5,5.5,1.3),c=(.2,.75,.35)),
        'Right globe':dict(at=(-42,-91,-10),r=(12,12,12),c=(.55,.8,.95))})
ORAL=dict(air=-650,  # cone-beam CT: muscle reads about -435, air -994
 ct='oral_ct.nii.gz', mr='oral_mr.nii.gz', tubes={
 'Right ICA':dict(r=2.6,c=(.85,.08,.08),p=[(-32,-24,-1),(-30.5,-25,4),(-26.5,-25.5,10),(-27.5,-22,18),(-30,-19.8,22),(-28.6,-19.5,26),(-29,-19,31)]),
 'Left ICA':dict(r=2.6,c=(.85,.08,.08),p=[(32,-23,-1),(31,-23.5,4),(27.5,-26,10),(30,-22.5,18),(32,-20,22),(31,-19,26),(31.4,-18.4,31)]),
 'Right vertebral artery':dict(r=1.8,c=(1,.35,.1),p=[(-28,-12,10),(-27,-4,15),(-22,5,19),(-14,1,22),(-8,-3,26),(-7,-6,31),(-4.5,-8,36)]),
 'Left vertebral artery':dict(r=1.8,c=(1,.35,.1),p=[(26,-8,10),(27,-3,15),(23,5,19),(16,1,22),(12.5,-3,26),(8,-6,31),(3,-8,36)])}, blobs={})
CASES={
 'endonasal':dict(HEAD,note='Septum and front of sphenoid opened by computer. This person has a partly empty sella, so CSF, not a normal gland, fills most of it.',entry=(-2,-112,-37),target=(-7,-42,-16),open_to=15,bone_too=True,radius=5.5,up=(0,0,1),depths=(20,46,62)),
 'transorbital':dict(HEAD,note='The globe is not moved: at surgery it is retracted medially. The first part of this path crosses it, so the direct view here is schematic.',entry=(-52,-94,-9),target=(-31,-56,-9),open_to=0,bone_too=False,radius=6,up=(0,0,1),depths=(12,25,36)),
 'transoral':dict(ORAL,note='Mouth is closed on this scan: tongue, palate and throat wall are opened by computer. Cone-beam CT shows soft tissue poorly.',entry=(0,-120,2),target=(0,-24,17),open_to=-6,bone_too=False,radius=11,up=(0,0,1),depths=(45,70,82)),
}
