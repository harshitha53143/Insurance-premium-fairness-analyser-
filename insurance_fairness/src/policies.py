"""Three illustrative policies: structured terms, a rating function and the policy wording.
All numbers are fictional - replace with real policies / paste real wording into the clause analyzer."""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


def _band(bands):
    def f(age):
        for mx, v in bands:
            if age <= mx:
                return v
        return bands[-1][1]
    return f


@dataclass
class Policy:
    name: str
    base: float
    age_factor: callable
    sex_load: dict
    region_load: dict
    smoker_load: float
    bmi_per_unit: float          # +x% per BMI point above 25
    ped_load: float
    sum_insured: int
    ped_wait_months: int
    copay_pct: float
    copay_from_age: int
    room_rent_capped: bool
    claim_settlement_ratio: float
    network_hospitals: int
    clauses: list = field(default_factory=list)

    def premium(self, age, sex, bmi, smoker, ped, region):
        p = self.base * self.age_factor(age) * self.sex_load.get(sex, 1) * self.region_load.get(region, 1)
        p *= self.smoker_load if smoker else 1
        p *= 1 + self.bmi_per_unit * max(bmi - 25, 0)
        p *= self.ped_load if ped else 1
        return float(p)

    def premium_for(self, df):
        return df.apply(lambda r: self.premium(r.age, r.sex, r.bmi, r.smoker, r.pre_existing, r.region), axis=1)


SECURELIFE = Policy("SecureLife Saver", 6500,
    _band([(25, .8), (35, 1.0), (45, 1.4), (55, 2.0), (65, 3.4), (200, 4.2)]),
    {"Female": 1.10}, {"Rural": 1.08, "Semi-urban": 1.03}, 1.35, .012, 1.40,
    500000, 48, 20, 55, True, 88, 4500, [
 "The policy covers in-patient hospitalisation expenses up to the sum insured of Rs 5,00,000.",
 "Pre-existing conditions shall not be covered until 48 months of continuous coverage have been completed.",
 "For insured persons aged above 55 years, a co-payment of 20% shall apply on every claim.",
 "Room rent is limited to 1% of the sum insured per day and all associated expenses shall be proportionately reduced.",
 "The Company reserves the right to revise the premium at any time at its sole discretion.",
 "Female policyholders shall be charged an additional loading of 10% on the base premium.",
 "Policyholders residing in rural pin codes are subject to a location surcharge of 8%.",
 "Any non-disclosure or misrepresentation, however minor, shall render the policy void and all claims repudiated.",
 "Claims must be intimated within 24 hours of hospitalisation failing which the claim stands rejected.",
 "Treatment of cataract, hernia and joint replacement is subject to sub-limits as per Annexure B.",
 "Lifestyle related conditions as determined by the Company shall be excluded.",
 "The Company may decline renewal if the insured has made more than two claims in a policy year.",
 "Complications of diabetes and hypertension are subject to a 20% deductible.",
 "Notwithstanding anything contained herein, the decision of the Company shall be final and binding.",
 "A free-look period of 30 days is available from the date of receipt of the policy.",
 "Cashless treatment is available at select hospitals only."])

HEALTHGUARD = Policy("HealthGuard Plus", 9000,
    _band([(25, .8), (35, 1.0), (45, 1.3), (55, 1.8), (65, 2.6), (200, 3.2)]),
    {}, {"Rural": 1.03}, 1.25, .010, 1.25,
    1000000, 24, 10, 60, True, 93, 9000, [
 "The policy covers in-patient hospitalisation expenses up to the sum insured of Rs 10,00,000.",
 "Pre-existing diseases are covered after 24 months of continuous coverage.",
 "For insured persons aged above 60 years, a co-payment of 10% shall apply on every claim.",
 "Room rent is covered up to a single private room; proportionate deduction applies if a higher category is chosen.",
 "Premium revisions are subject to prior IRDAI approval with 90 days written notice.",
 "Treatment of cataract and joint replacement is capped at Rs 40,000 per eye and Rs 1,50,000 per joint.",
 "Non-disclosure of material facts may result in repudiation of the claim after inquiry.",
 "Claims should be intimated within 48 hours of hospitalisation; late intimation is condoned for valid reasons.",
 "Cumulative bonus of 10% of sum insured is added for every claim-free year.",
 "A free-look period of 30 days is available from the date of receipt of the policy.",
 "Cashless treatment is available at all network hospitals listed on the website.",
 "Annual preventive health check-up is provided free of cost."])

FAMILYFIRST = Policy("FamilyFirst Premier", 12500,
    lambda a: 1.04 ** (a - 30),
    {}, {}, 1.20, .008, 1.15,
    1500000, 12, 0, 999, False, 96, 12000, [
 "The policy covers in-patient hospitalisation expenses up to the sum insured of Rs 15,00,000.",
 "Pre-existing diseases are covered after 12 months of continuous coverage.",
 "Co-payment, if any, is stated in the policy schedule and does not change with age.",
 "Room rent is not capped and no proportionate deduction applies.",
 "Premium revisions require prior approval of IRDAI and 90 days written notice.",
 "Premium is not loaded on the basis of gender or place of residence.",
 "Claims should be intimated within 7 days of hospitalisation.",
 "The sum insured can be restored once in a policy year after exhaustion.",
 "The policy will be renewed for life subject to payment of premium.",
 "Mental illness is covered as per the Mental Healthcare Act.",
 "Cashless treatment is available at all network hospitals listed on the website.",
 "Annual preventive health check-up is provided free of cost."])

POLICIES = [SECURELIFE, HEALTHGUARD, FAMILYFIRST]
