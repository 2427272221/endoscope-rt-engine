#pragma once

#include "rt_c_api.h"
#include "lumen_optics.hpp"
#include "lumen_odometry.hpp"
#include "multi_lesion_tracker.hpp"
#include "workflow_phase.hpp"
#include "audit_ledger.hpp"
#include "lumen_mosaic.hpp"
#include "specular_restorer.hpp"
#include "boundary_uncertainty.hpp"
#include "polyp_memory_tracker.hpp"
#include <optional>

#include <cstdint>
#include <string>
#include <vector>

namespace rt {

struct ClinicalStats {
    bool clinical_interlock_active = false;
    std::uint64_t audit_chain_length = 0;
    PhysicalMorphology morphology{};
    VesselnessStats vessels{};
    EventMetrics events{};
    InstrumentStats instrument{};
    LumenStats lumen{};
    SpecularStats specular{};
    BoundaryStats boundary{};
    OdometryStats odometry{};
    std::uint32_t clinical_bundle_exports = 0;
    MultiLesionStats multi{};
};

class ClinicalInterlock {
public:
    bool observe(bool bypass, double latency_ms, double target_ms,
                 float confidence_scale, AuditLedger& audit);
private:
    int severe_frames_ = 0;
    bool active_ = false;
};

struct ClinicalReport {
    bool nominal_distance = false;
    std::int32_t frame_index = -1;
    std::int32_t frame_width = 0;
    std::int32_t frame_height = 0;
    std::int64_t pts_us = -1;
    RtPhysicalSize physical{};
    RtRefinement refinement{};
    PhysicalMorphology morphology{};
    VesselnessStats vessels{};
    std::optional<EventMetrics> events;
    LumenOptics optics{};
    WorkflowStats workflow{};
    std::optional<InstrumentStats> instrument;
    std::optional<LumenStats> lumen;
    std::optional<SpecularStats> specular;
    std::optional<BoundaryStats> boundary;
    std::optional<MultiLesionStats> multi;
    std::vector<PhaseStart> timeline;
    bool clinical_interlock_active = false;
    std::uint64_t audit_chain_length = 0;
};

PhysicalMorphology quantify_morphology(const RtPhysicalSize& physical,
                                       const RtRefinement& refinement,
                                       int frame_width, int frame_height,
                                       const CameraIntrinsics& intrinsics);

std::vector<std::uint8_t> encode_dicom_sr(const ClinicalReport& report);
std::string encode_fhir_bundle(const ClinicalReport& report);

}  // namespace rt
