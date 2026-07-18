import pytest

from indic_phi.schema import Persona


@pytest.fixture
def persona():
    return Persona(
        id="p-test-001",
        language="hi",
        script="Deva",
        state="उत्तर प्रदेश",
        state_code="UP",
        district="लखनऊ",
        pin="226001",
        gender="M",
        age=54,
        dob="12/03/1972",
        name_native="रमेश कुमार वर्मा",
        name_roman="Ramesh Kumar Verma",
        surname_roman="Verma",
        relative_name="सुरेश वर्मा",
        relative_relation="पिता",
        occupation="किसान",
        religion="हिंदू",
        extra={
            "gender_native": "पुरुष",
            "address_native": "म.नं. 42, गांधी नगर",
            "place_of_birth": "कानपुर",
            "employer": "स्वरोजगार",
            "language_native": "हिंदी",
            "hospital_name": "जिला अस्पताल लखनऊ",
            "physician_name": "डॉ. ए. के. सिंह",
            "asha_worker_name": "सुनीता देवी",
            "village": "रामपुर",
        },
    )
