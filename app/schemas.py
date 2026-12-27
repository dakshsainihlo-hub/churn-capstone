from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ChurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenure_months: int = Field(strict=True, ge=0, le=120)
    monthly_charges_usd: float = Field(strict=True, ge=0, le=500, allow_inf_nan=False)
    contract: Literal["Month-to-month", "One year", "Two year"]
    internet_service: Literal["DSL", "Fiber optic", "No"]
    payment_method: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    tech_support: Literal["Yes", "No", "No internet service"]
    paperless_billing: Literal["Yes", "No"]

    @model_validator(mode="after")
    def consistent(self):
        no_internet = self.internet_service == "No"
        says_no_internet = self.tech_support == "No internet service"
        if no_internet != says_no_internet:
            raise ValueError(
                "tech_support must be 'No internet service' exactly when internet_service is 'No'"
            )
        return self