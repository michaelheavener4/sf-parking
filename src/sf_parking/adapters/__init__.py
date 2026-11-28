"""Provider-specific source adapters.

Adapters are the only place where provider/API knowledge lives; the generic
framework (sf_parking.ingestion.framework) consumes them via the Adapter
protocol. Register new adapters here so the YAML registry can resolve them.
"""

from .datasf import (
    DataSFGarageAvailabilityAdapter,
    DataSFMeterPoliciesAdapter,
    DataSFMeterTransactionsAdapter,
    DataSFParkingCitationsAdapter,
    DataSFParkingMetersAdapter,
    DataSFStreetSweepingAdapter,
)

ADAPTERS = {
    DataSFMeterTransactionsAdapter.registry_key: DataSFMeterTransactionsAdapter,
    DataSFParkingMetersAdapter.registry_key: DataSFParkingMetersAdapter,
    DataSFMeterPoliciesAdapter.registry_key: DataSFMeterPoliciesAdapter,
    DataSFGarageAvailabilityAdapter.registry_key: DataSFGarageAvailabilityAdapter,
    DataSFStreetSweepingAdapter.registry_key: DataSFStreetSweepingAdapter,
    DataSFParkingCitationsAdapter.registry_key: DataSFParkingCitationsAdapter,
}

__all__ = [
    "ADAPTERS",
    "DataSFGarageAvailabilityAdapter",
    "DataSFMeterPoliciesAdapter",
    "DataSFMeterTransactionsAdapter",
    "DataSFParkingCitationsAdapter",
    "DataSFParkingMetersAdapter",
    "DataSFStreetSweepingAdapter",
]
