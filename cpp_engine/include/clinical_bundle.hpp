#pragma once

#include "clinical_interop.hpp"
#include "lumen_odometry.hpp"

namespace rt {

std::vector<std::uint8_t> encode_clinical_bundle(const ClinicalReport& report, const PhotoSnapshot& photos,
                                                const std::vector<AuditEntry>& audit, const OdometryStats& odom);

} // namespace rt
