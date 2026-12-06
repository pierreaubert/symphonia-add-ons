use crate::types::{
    AudioElement, CodecConfig, ElementConfig, MixPresentation, ParameterBlockSpec,
    ParameterDataKind, ReconGainLayout,
};
use std::collections::HashMap;

/// Parsed descriptor section of an IAMF stream
#[derive(Debug, Clone)]
pub struct IamfDescriptors {
    pub primary_profile: u8,
    pub additional_profile: u8,
    pub codec_configs: Vec<CodecConfig>,
    pub audio_elements: Vec<AudioElement>,
    pub mix_presentations: Vec<MixPresentation>,
}

impl IamfDescriptors {
    /// Build a `parameter_id -> kind` map from all `audio_element` parameter
    /// definitions. Parameter blocks in temporal units reference these IDs;
    /// the kind drives `parse_parameter_block_with_kind` payload dispatch.
    #[must_use]
    pub fn parameter_kinds(&self) -> HashMap<u32, ParameterDataKind> {
        let mut map = HashMap::new();
        for ae in &self.audio_elements {
            for pd in &ae.parameter_definitions {
                map.insert(pd.parameter_id, pd.parameter_kind);
            }
        }
        map
    }

    /// Build a `parameter_id -> ParameterBlockSpec` map from all audio-element
    /// and mix-presentation parameter definitions, preserving
    /// `param_definition_mode == 0` timing for `parse_parameter_block_with_specs`.
    #[must_use]
    pub fn parameter_specs(&self) -> HashMap<u32, ParameterBlockSpec> {
        let mut map = HashMap::new();
        let all_defs = self
            .audio_elements
            .iter()
            .flat_map(|ae| ae.parameter_definitions.iter())
            .chain(
                self.mix_presentations
                    .iter()
                    .flat_map(|mp| mp.parameter_definitions.iter()),
            );
        for pd in all_defs {
            map.insert(
                pd.parameter_id,
                ParameterBlockSpec {
                    parameter_kind: pd.parameter_kind,
                    param_definition_mode: pd.param_definition_mode,
                    duration: pd.duration,
                    constant_subblock_duration: pd.constant_subblock_duration,
                    subblock_durations: pd.subblock_durations.clone(),
                },
            );
        }
        map
    }

    /// Build a `parameter_id -> ReconGainLayout` map from channel audio
    /// elements that define a `ReconGain` parameter. The parser needs the
    /// owning element's layer flags to know how many gain bytes follow.
    #[must_use]
    pub fn recon_layouts(&self) -> HashMap<u32, ReconGainLayout> {
        let mut map = HashMap::new();
        for ae in &self.audio_elements {
            let defines_recon = ae
                .parameter_definitions
                .iter()
                .any(|pd| pd.parameter_kind == ParameterDataKind::ReconGain);
            if !defines_recon {
                continue;
            }
            if let ElementConfig::Channel(config) = &ae.element_config {
                let layers = &config.layers;
                let num_layers = config.num_layers;
                for pd in &ae.parameter_definitions {
                    if pd.parameter_kind != ParameterDataKind::ReconGain {
                        continue;
                    }
                    map.entry(pd.parameter_id)
                        .or_insert_with(|| ReconGainLayout {
                            num_layers,
                            layers_present: layers
                                .iter()
                                .map(|layer| layer.recon_gain_is_present)
                                .collect(),
                        });
                }
            }
        }
        map
    }
}
