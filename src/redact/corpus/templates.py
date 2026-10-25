"""Sentence and header templates for each note type.

Placeholders in braces are resolved by the generator. PHI placeholders become
gold spans; the others (hospital, drug, vitals, bare years, ages under 90)
are distractors chosen to resemble PHI in surface form without being PHI.
"""

from __future__ import annotations

HEADER_KV: dict[str, list[str]] = {
    "common": [
        "Patient Name: {pt_name}",
        "Name: {pt_name}",
        "Patient: {pt_name}",
        "Pt. Name: {pt_formal}",
    ],
    "id": [
        "MRN: {mrn}",
        "UHID: {mrn}",
        "Hosp. No.: {mrn}",
        "Medical Record No.: {mrn}",
        "Patient ID: {mrn}",
        "CR No.: {mrn}",
    ],
    "dob": [
        "DOB: {dob}",
        "Date of Birth: {dob}",
        "D.O.B: {dob}",
    ],
    "age": [
        "Age/Sex: {age}/{sex}",
        "Age: {age} years   Sex: {sex_word}",
        "Age: {age} Y   Gender: {sex_word}",
    ],
    "address": [
        "Address: {address}",
        "Residential Address: {address}",
        "Address:\n{address2}",
        "Permanent Address: {address}",
    ],
    "contact": [
        "Phone: {phone}",
        "Mobile: {phone}",
        "Contact No.: {phone}",
        "Tel: {phone}  Alt: {alt_phone}",
        "Phone: {phone}   Email: {email}",
        "Email: {email}",
        "Emergency Contact: {rel_name} ({rel_rel}) {alt_phone}",
    ],
    "national_id": [
        "Aadhaar No.: {national_id}",
        "Aadhaar: {national_id}",
        "SSN: {national_id}",
        "Social Security No.: {national_id}",
        "ID Proof (Aadhaar): {national_id}",
    ],
    "insurance": [
        "Insurance: {health_plan}",
        "Policy No.: {health_plan}",
        "Member ID: {health_plan}",
        "Health Plan ID: {health_plan}",
        "TPA / Insurer ID: {health_plan}",
        "Account No.: {account}",
        "Billing Account: {account}",
        "Bill No.: {account}",
    ],
    "dates": [
        "Date of Admission: {adm_date}",
        "DOA: {adm_date}   DOD: {dis_date}",
        "Admitted: {adm_date}",
        "Admission Date: {adm_date}  Discharge Date: {dis_date}",
    ],
    "doctor": [
        "Attending Physician: Dr. {dr_name} ({dr_specialty})",
        "Consultant: Dr. {dr_name}, Reg. No. {dr_reg}",
        "Treating Doctor: Dr. {dr_name} | Reg No: {dr_reg}",
        "Under the care of: Dr. {dr_name}",
        "Referred by: Dr. {cons_name}",
    ],
    "hospital": [
        "Hospital: {hospital}",
        "Facility: {hospital}, {hospital_city}",
        "Unit: {ward}, {hospital}",
    ],
}

CHIEF_COMPLAINT: list[str] = [
    "CHIEF COMPLAINT: {complaint} for {duration}.",
    "Chief complaint: {complaint} since {duration}.",
    "Presenting complaint: {complaint}, {duration} duration.",
    "C/O {complaint} x {duration}.",
]

HPI: list[str] = [
    "{pt_name} is a {age}-year-old {sex_word} from {city} who presented to {hospital} on {adm_date} with {complaint}.",
    "{Mr} {pt_last}, {age} years old, was brought to the emergency department on {adm_date} by {his} {rel_rel} {rel_first} with {complaint}.",
    "The patient is a {age} year old {sex_word} with a known history of {dx} who reports {complaint} for {duration}.",
    "{pt_first} was last seen in the outpatient clinic on {event_date} by Dr. {cons_name}, when {he} was advised {drug}.",
    "{He} was previously admitted to {hospital} in {year} for {dx2}.",
    "Symptoms began around {event_date} and worsened over the past {duration}.",
    "{He} denies chest pain, fever or recent travel. {His} {rel_rel}, {rel_name} ({rel_age} years), confirms the history.",
    "Per the referral letter from Dr. {cons_name} dated {event_date}, {he} had been managed conservatively with {drug} and {drug2}.",
    "{Mr} {pt_last} lives at {address} with {his} {rel_rel}.",
    "The patient, aged {age}, is a resident of {city} and works as a {occupation}.",
    "Review of systems otherwise negative. {He} was seen by Dr. {dr_name} on arrival.",
    "{pt_name} ({age}/{sex}) was transferred from {other_hospital} after initial stabilisation.",
    "Known case of {dx} since {year}, on {drug} {dose}.",
    "History obtained from the patient and from {his} {rel_rel} {rel_first} ({rel_age} y).",
]

PAST_HISTORY: list[str] = [
    "PAST MEDICAL HISTORY: {dx} diagnosed in {year}; {dx2} on {drug}.",
    "Past history: {dx}, {dx2}. {eponym_sentence}",
    "Surgical history: {procedure} in {year} at {other_hospital}.",
    "Allergies: {allergy}. Immunisations up to date as of {year}.",
    "Medications prior to admission: {drug} {dose}, {drug2} {dose2}.",
    "No known drug allergies. {eponym_sentence}",
]

SOCIAL_HISTORY: list[str] = [
    "SOCIAL HISTORY: Lives in {city} with family. {smoking}. Occupation: {occupation}.",
    "Social: {smoking}; alcohol {alcohol}. Resides at {address}.",
    "Patient resides at {address}. Can be reached on {phone}.",
    "{He} drives a car registered {vehicle} and was the driver in the collision.",
    "Involved in a road traffic accident; vehicle {vehicle} (VIN {vin}) towed from the scene.",
    "Driving licence number {dl_no} verified at the time of police intimation.",
    "Email on file: {email}. Preferred language: {language}.",
    "Lives alone; {rel_rel} {rel_name} ({rel_age}) visits daily and can be contacted on {alt_phone}.",
]

FAMILY_HISTORY: list[str] = [
    "FAMILY HISTORY: Father died at {rel_age} of {dx}. Mother alive, {rel_age2}, with {dx2}.",
    "Family history: {rel_rel} {rel_first} has {dx}; no history of malignancy.",
    "Family history non-contributory.",
    "Brother ({rel_age}) with {dx}; sister ({rel_age2}) healthy.",
]

EXAMINATION: list[str] = [
    "EXAMINATION: Afebrile. BP {bp} mmHg, HR {hr}/min, RR {rr}/min, SpO2 {spo2}% on room air, Temp {temp} F.",
    "On examination the patient was alert and oriented. GCS 15/15. Pulse {hr}, BP {bp}.",
    "Vitals: T {temp}, P {hr}, BP {bp}, SpO2 {spo2}%. Weight {weight} kg, height {height} cm.",
    "CVS: S1 S2 normal, no murmur. RS: bilateral {lung_finding}. Abdomen: soft, {abd_finding}. {eponym_sentence}",
    "Neurological examination grossly intact. Babinski negative bilaterally. Glasgow Coma Scale 15.",
    "Pedal oedema present; {eponym_sentence}",
]

INVESTIGATIONS: list[str] = [
    "INVESTIGATIONS ({adm_date}): Hb {hb} g/dL, TLC {tlc}/cumm, Platelets {plt} lakh/cumm, Creatinine {creat} mg/dL, Sodium {na} mEq/L, Potassium {k} mEq/L.",
    "Labs on {img_date}: glucose {glucose} mg/dL, HbA1c {hba1c}%, urea {urea} mg/dL.",
    "ECG dated {adm_date}: {ecg_finding}. Troponin I {trop} ng/mL.",
    "Chest X-ray ({img_date}) reported by Dr. {rad_name}: {cxr_finding}.",
    "CT scan performed on {img_date} at {hospital}; see separate radiology report.",
    "Blood culture sent on {adm_date}; results awaited. Repeat labs planned for {dis_date}.",
    "ICD-10 code {icd}. CPT {cpt}. Serum B12 {b12} pg/mL.",
]

ASSESSMENT_PLAN: list[str] = [
    "ASSESSMENT: {dx}, likely secondary to {dx2}.",
    "PLAN: Start {drug} {dose}; continue {drug2}. Monitor renal function daily.",
    "Plan: IV fluids, {drug} {dose}, physiotherapy. Discussed with Dr. {cons_name} over phone ({cons_phone}).",
    "Code status discussed with the patient and {his} {rel_rel} {rel_name} on {adm_date}: full code.",
    "Case discussed with Dr. {dr_name} ({dr_specialty}). Tentative discharge on {dis_date}.",
    "Consent for the procedure signed by {rel_name} ({rel_rel}), Aadhaar {national_id}, on {proc_date}.",
    "Insurance pre-authorisation submitted under policy {health_plan} to the TPA on {adm_date}.",
    "Patient portal account created: {url}. Login details sent to {email}.",
]

HOSPITAL_COURSE: list[str] = [
    "HOSPITAL COURSE: {pt_name} was admitted on {adm_date} with {complaint} and treated for {dx} with {drug} and {drug2}.",
    "{He} improved steadily and was mobilising independently by {proc_date}.",
    "On {proc_date} {he} underwent {procedure} by Dr. {cons_name} ({cons_specialty}) without complication.",
    "A {device_kind} ({device_make}) was implanted on {proc_date}; serial number {device_sn}, UDI {udi}.",
    "Pacemaker interrogation on {img_date} showed normal device function (S/N {device_sn}).",
    "Insulin pump (serial {device_sn}) settings were reviewed by the diabetes educator.",
    "Repeat imaging on {img_date} was reviewed with Dr. {rad_name}: {cxr_finding}.",
    "{Mr} {pt_last} developed {complication} on day {los_day}, managed with {drug}.",
    "{His} {rel_rel} {rel_first} was updated daily by telephone on {alt_phone}.",
    "Telemedicine follow-up arranged; the family joined the video call from IP {ip} on {dis_date}.",
    "Condition at discharge: stable, afebrile, tolerating oral diet.",
]

DISCHARGE_MEDS: list[str] = [
    "DISCHARGE MEDICATIONS: 1. {drug} {dose} once daily. 2. {drug2} {dose2} twice daily. 3. {drug3} as needed.",
    "Medications: {drug} {dose} OD, {drug2} {dose2} BD for 5 days, {drug3} SOS.",
    "Continue {drug} and {drug2}. Stop {drug3}.",
]

FOLLOW_UP: list[str] = [
    "FOLLOW UP: Review in {dr_specialty} OPD on {fu_date} with Dr. {dr_name}.",
    "Follow up with Dr. {cons_name} on {fu_date} at {hospital}. Appointments: {hosp_phone}.",
    "Return to the emergency department if symptoms recur. Helpline {hosp_phone}.",
    "Lab review on {fu_date}; results will be shared on the portal {url}.",
    "Next visit {fu_partial}; contact Dr. {dr_name} at {dr_email} for queries.",
    "Report to {ward} on {fu_date} between 9 and 11 am.",
]

BILLING: list[str] = [
    "INSURANCE / BILLING: Policy {health_plan}; claim submitted under account {account}.",
    "Billing account {account} settled on {dis_date}. Cashless approval via {health_plan}.",
    "Final bill no. {account}; insurer reference {health_plan}.",
]

SIGNATURE: list[str] = [
    "Dr. {dr_name}\n{dr_specialty}\nReg. No. {dr_reg}\n{hospital}\nPh: {dr_phone} | {dr_email}",
    "Signed: Dr. {dr_name} ({dr_specialty}), Reg No {dr_reg}, on {dis_date}.",
    "Dictated by Dr. {dr_name}, {dr_specialty}. Transcribed {dis_date}. Contact: {dr_phone}.",
    "Electronically signed by Dr. {dr_name} | NPI/Reg {dr_reg} | {dr_email}",
    "Dr. {dr_name}, {dr_specialty}\n{hospital}, {hospital_city}\nTel {dr_phone}",
]

RADIOLOGY_INDICATION: list[str] = [
    "CLINICAL INDICATION: {complaint}; rule out {dx}.",
    "Indication: {age}-year-old {sex_word} with {dx}, evaluate {complaint}.",
    "History: {complaint}. Referred by Dr. {dr_name} ({dr_specialty}).",
]

RADIOLOGY_TECHNIQUE: list[str] = [
    "TECHNIQUE: {modality} of the {region} performed on {img_date} {contrast}.",
    "Technique: {modality} {region} {contrast}. Comparison: study dated {event_date}.",
    "{modality} {region} without complication. Prior study from {event_date} available for comparison.",
]

RADIOLOGY_FINDINGS: list[str] = [
    "FINDINGS: {cxr_finding}. Cardiomediastinal silhouette within normal limits.",
    "Findings: {rad_finding}. No pleural effusion. Osseous structures unremarkable.",
    "A {device_kind} is noted in situ, leads intact, serial {device_sn} per the implant card.",
    "Surgical clips in the right upper quadrant consistent with prior {procedure}. {eponym_sentence}",
    "{rad_finding}. Incidental {incidental}.",
    "Comparison with the study from {event_date} shows {change}.",
]

RADIOLOGY_IMPRESSION: list[str] = [
    "IMPRESSION: 1. {rad_finding}. 2. {incidental}.",
    "Impression: {rad_finding}. Recommend follow-up imaging on {fu_date}.",
    "IMPRESSION: No acute abnormality. Discussed with Dr. {dr_name} by telephone ({dr_phone}) on {img_date}.",
    "Critical finding communicated to Dr. {dr_name} at {img_time} on {img_date}.",
]

RADIOLOGY_SIGNATURE: list[str] = [
    "Reported by Dr. {rad_name}, Consultant Radiologist, Reg. No. {rad_reg}\nDictated: {img_date}  Transcribed: {img_date}",
    "Dr. {rad_name}\nDepartment of Radiology, {hospital}\nReg No {rad_reg} | {rad_email}",
    "Electronically signed: Dr. {rad_name} ({rad_reg}) on {img_date}.",
]

PROGRESS: list[str] = [
    "PROGRESS NOTE {proc_date}\nS: {Mr} {pt_last} reports {symptom_status}. Slept well. {His} {rel_rel} at bedside.",
    "O: T {temp} F, HR {hr}, BP {bp}, SpO2 {spo2}% RA. Chest: {lung_finding}. Abdomen {abd_finding}.",
    "Labs today: Hb {hb}, creatinine {creat}, Na {na}, K {k}. Cultures from {adm_date} negative to date.",
    "A/P: {dx}, improving. Continue {drug} {dose}. Switch {drug2} to oral. Day {los_day} of admission.",
    "Plan to discharge on {dis_date} if afebrile for 24 hours. Family ({rel_name}, {alt_phone}) informed.",
    "Seen with Dr. {dr_name}. Will re-examine at {img_time}.",
    "Pt {pt_initials}, MRN {mrn}, bed {bed}. {complaint} resolving.",
    "Device check: {device_kind} S/N {device_sn} functioning normally.",
]

LETTER: list[str] = [
    "Dear Dr. {cons_name},\n\nRe: {pt_name}, DOB {dob}, {address}\nMRN {mrn}\n\nThank you for referring {Mr} {pt_last}, whom I reviewed on {fu_date} at {hospital}.",
    "Dear Dr. {cons_last},\n\nRE: {Mr} {pt_first} {pt_last} ({age} {sex}), {address}\n\nI saw this patient in the {dr_specialty} clinic on {fu_date}.",
    "To whom it may concern,\n\nThis is to certify that {pt_name}, aged {age} years, Aadhaar {national_id}, was admitted to {hospital} from {adm_date} to {dis_date} under my care.",
    "Dear Dr. {cons_name},\n\nRe: {pt_name} (DOB {dob})\n\n{Mr} {pt_last} attended a video consultation on {fu_date} from IP address {ip}; the consent form was returned from {email}.",
]

LETTER_BODY: list[str] = [
    "{He} has a history of {dx} and {dx2} and is currently on {drug} {dose} and {drug2} {dose2}.",
    "Blood pressure in clinic was {bp} and {he} reports {symptom_status}.",
    "I have requested {modality} of the {region}, which {he} will have at {hospital} on {img_date}.",
    "I would be grateful if you could continue {drug} and review {him} in {duration}.",
    "{He} can be contacted on {phone} or at {email}. {His} {rel_rel} {rel_name} ({alt_phone}) is the next of kin.",
    "Insurance details: {health_plan}. The claim form has been sent to the TPA.",
    "The patient was advised to view results on {url} and to call {hosp_phone} with any concerns.",
    "I will see {him} again on {fu_date}.",
]

LETTER_CLOSE: list[str] = [
    "Yours sincerely,\n\nDr. {dr_name}\n{dr_specialty}\nReg. No. {dr_reg}\n{hospital}\n{dr_email}",
    "Kind regards,\nDr. {dr_name}\nConsultant, {dr_specialty}\n{hospital}, {hospital_city}\nTel: {dr_phone}",
    "With regards,\n\nDr. {dr_name} ({dr_reg})\ncc: Dr. {cons_name}",
]

TABLE_HEADER: list[str] = [
    "| Patient | {pt_name} | MRN | {mrn} |\n| DOB | {dob} | Age/Sex | {age}/{sex} |\n| Phone | {phone} | Email | {email} |\n| Address | {address} | Insurance | {health_plan} |",
    "PATIENT\t{pt_name}\tUHID\t{mrn}\nDOB\t{dob}\tAGE\t{age}\nPHONE\t{phone}\tAADHAAR\t{national_id}\nADDRESS\t{address}",
    "Name ........: {pt_formal}\nMRN .........: {mrn}\nDOB .........: {dob}\nAge/Sex .....: {age} / {sex}\nContact .....: {phone}\nAddress .....: {address}",
]

# Distractor vocab pools (never PHI).
COMPLAINTS = (
    "shortness of breath",
    "chest pain",
    "fever with chills",
    "abdominal pain",
    "altered sensorium",
    "generalised weakness",
    "swelling of both legs",
    "productive cough",
    "giddiness",
    "burning micturition",
    "left-sided weakness",
    "fall at home",
    "vomiting and loose stools",
    "headache",
    "palpitations",
    "haematemesis",
    "reduced oral intake",
)
DURATIONS = (
    "two days",
    "three days",
    "one week",
    "ten days",
    "two weeks",
    "one month",
    "six hours",
    "the past 48 hours",
    "five days",
)
DIAGNOSES = (
    "type 2 diabetes mellitus",
    "hypertension",
    "chronic kidney disease stage 3",
    "coronary artery disease",
    "COPD",
    "atrial fibrillation",
    "hypothyroidism",
    "congestive heart failure",
    "community-acquired pneumonia",
    "urinary tract infection",
    "acute pancreatitis",
    "ischaemic stroke",
    "iron deficiency anaemia",
    "bronchial asthma",
    "cirrhosis",
    "osteoarthritis",
    "Parkinson's disease",
    "Alzheimer's dementia",
    "Crohn's disease",
    "Graves' disease",
    "Hodgkin lymphoma",
    "Addison's disease",
    "Bell's palsy",
    "Guillain-Barre syndrome",
    "Paget's disease of bone",
    "Wilson's disease",
)
PROCEDURES = (
    "laparoscopic cholecystectomy",
    "coronary angioplasty",
    "total knee replacement",
    "appendicectomy",
    "hernia repair",
    "cataract surgery",
    "permanent pacemaker implantation",
    "percutaneous nephrolithotomy",
    "CABG",
    "hemiarthroplasty",
)
COMPLICATIONS = (
    "hospital-acquired pneumonia",
    "acute kidney injury",
    "hypokalaemia",
    "delirium",
    "a urinary tract infection",
    "a transfusion reaction",
    "hypoglycaemia",
)
DEVICE_KINDS = (
    "dual-chamber pacemaker",
    "implantable cardioverter defibrillator",
    "insulin pump",
    "continuous glucose monitor",
    "left ventricular assist device",
    "cochlear implant",
    "orthopaedic hip prosthesis",
)
DEVICE_MAKES = (
    "Medtronic Azure XT DR",
    "Boston Scientific Accolade",
    "Abbott Assurity MRI",
    "Biotronik Edora 8",
    "Medtronic MiniMed 780G",
    "Dexcom G7",
    "Zimmer Biomet Taperloc",
)
ALLERGIES = (
    "penicillin (rash)",
    "sulfa drugs",
    "none known",
    "contrast media (urticaria)",
    "aspirin (bronchospasm)",
)
SMOKING = (
    "Non-smoker",
    "Ex-smoker, quit 10 years ago",
    "Smokes 10 cigarettes a day",
    "Chews tobacco",
    "Never smoked",
)
ALCOHOL = ("none", "occasional", "30 g per day", "none for 5 years")
OCCUPATIONS = (
    "retired teacher",
    "farmer",
    "shopkeeper",
    "homemaker",
    "retired bank officer",
    "driver",
    "software engineer",
    "retired army officer",
    "tailor",
    "accountant",
    "nurse",
    "construction worker",
)
LANGUAGES = ("Hindi", "English", "Tamil", "Bengali", "Marathi", "Spanish", "Punjabi")
LUNG_FINDINGS = (
    "basal crepitations",
    "vesicular breath sounds",
    "scattered wheeze",
    "reduced air entry at the right base",
    "coarse crackles",
)
ABD_FINDINGS = (
    "non-tender",
    "mild epigastric tenderness",
    "distended with shifting dullness",
    "soft with no organomegaly",
)
ECG_FINDINGS = (
    "sinus rhythm, no acute ST changes",
    "atrial fibrillation with controlled ventricular rate",
    "left bundle branch block",
    "sinus tachycardia",
    "first degree AV block",
)
CXR_FINDINGS = (
    "right lower zone consolidation",
    "clear lung fields",
    "bilateral pleural effusions",
    "cardiomegaly with pulmonary venous congestion",
    "hyperinflated lungs",
    "a 1.2 cm nodule in the left upper lobe",
)
RAD_FINDINGS = (
    "no acute intracranial haemorrhage",
    "a 3.4 cm hypodense lesion in segment VI of the liver",
    "degenerative changes of the lumbar spine",
    "mild cardiomegaly",
    "a small right pleural effusion",
    "fatty infiltration of the liver",
    "bilateral renal cortical cysts",
    "a 6 mm calculus at the right vesico-ureteric junction",
)
INCIDENTALS = (
    "a 4 mm thyroid nodule",
    "cholelithiasis",
    "a simple left renal cyst",
    "mild hepatic steatosis",
    "degenerative spondylosis",
)
CHANGES = (
    "interval resolution of the consolidation",
    "no significant interval change",
    "slight increase in the effusion",
    "new atelectasis at the left base",
)
MODALITIES = ("CT", "MRI", "Ultrasound", "Chest radiograph", "CT angiography", "HRCT")
REGIONS = ("chest", "abdomen and pelvis", "brain", "lumbar spine", "neck", "KUB region")
CONTRASTS = ("with intravenous contrast", "without contrast", "after 80 mL of non-ionic contrast", "")
SYMPTOM_STATUS = (
    "feeling better",
    "less breathless",
    "persistent cough",
    "no further fever",
    "mild abdominal discomfort",
    "improved appetite",
)
EPONYM_SENTENCES = (
    "Murphy's sign negative.",
    "Homan's sign absent bilaterally.",
    "Kernig and Brudzinski signs negative.",
    "Foley catheter in situ, draining clear urine.",
    "Ryle's tube removed on day 2.",
    "Trousseau and Chvostek signs negative.",
    "Wells score 2, low probability.",
    "Child-Pugh class B cirrhosis.",
    "Glasgow Coma Scale 14/15.",
    "Allen's test normal in both hands.",
    "Romberg negative; Rinne and Weber tests normal.",
    "Started on Ringer's lactate; Hartmann's solution available.",
    "Swan-Ganz catheter not required.",
    "Mallampati class II airway.",
    "Barrett's oesophagus on prior endoscopy.",
    "Virchow's node not palpable.",
    "Cushing's syndrome excluded on overnight dexamethasone suppression.",
    "Raynaud's phenomenon noted in winter months.",
    "Lachman and McMurray tests negative.",
    "Tinel's and Phalen's signs positive at the right wrist.",
)
WARDS = (
    "Ward 4B",
    "Medical ICU",
    "CCU",
    "Ward 7, bed 12",
    "Geriatric Unit",
    "Surgical HDU",
    "Male Medical Ward",
    "Female Medical Ward",
)
ICD_CODES = ("E11.9", "I10", "J18.9", "N18.3", "I48.0", "K85.9", "I63.9", "D50.9", "J44.1", "I50.9")
CPT_CODES = ("99223", "99233", "71046", "74177", "93000", "36415")
DOSES = (
    "500 mg",
    "40 mg",
    "10 mg",
    "5 mg",
    "1 g",
    "75 mg",
    "25 mg",
    "100 mg",
    "20 mg",
    "2.5 mg",
    "850 mg",
    "0.5 mg",
)
