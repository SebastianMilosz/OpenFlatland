#include "artificial_neuron_engine.hpp"
#include "neuron_layer_ray.hpp"
#include "neuron_layer_vector.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
ArtificialNeuronEngine::ArtificialNeuronEngine( const std::string& name, ObjectNode* parent ) :
    Object( name, parent ),
    Input(this, "Input" , thrust::host_vector<float>(), cPropertyInfo().Kind( KIND_VECTOR_THRUST_HOST, KIND_REAL ).
                                                                        Description("Input") , [this]() -> const thrust::host_vector<float>&
                                                                        {
                                                                            return this->m_vectInData;
                                                                        }),
    Output(this, "Output", thrust::host_vector<float>(), cPropertyInfo().Kind( KIND_VECTOR_THRUST_HOST, KIND_REAL ).
                                                                         Description("Output"), [this]() -> const thrust::host_vector<float>&
                                                                        {
                                                                            return this->m_vectOutData;
                                                                        }),
    m_InputsObjects("NeuronInputsObjects", this),
    m_OutputsObjects("NeuronOutputsObjects", this),
    m_NeuronCellPool("NeuronCellPool", this),
    m_visionLength(1.0F)
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool ArtificialNeuronEngine::HasWiring() const
{
    return (m_InputsObjects.Count() > 0U) || (m_OutputsObjects.Count() > 0U);
}

/*****************************************************************************/
/**
  * @brief Inputs: vision rays and energy level, output: motor neurons.
  *        Links are relative to the layer: layer / container / engine / entity
 **
******************************************************************************/
void ArtificialNeuronEngine::CreateDefaultWiring()
{
    codeframe::ObjectNode& inputs  = m_InputsObjects;
    codeframe::ObjectNode& outputs = m_OutputsObjects;

    (void)inputs.Create ( "NeuronLayerRay"   , "NeuronLayerRayObj"   , { codeframe::VariantValue("href", "../../../Vision.VisionVector") } );
    (void)inputs.Create ( "NeuronLayerVector", "NeuronLayerVectorObj", { codeframe::VariantValue("href", "../../../Energy.EnergyVector") } );
    (void)inputs.Create ( "NeuronLayerVector", "NeuronLayerVectorObj", { codeframe::VariantValue("href", "../../../Scent.ScentVector") } );
    (void)inputs.Create ( "NeuronLayerVector", "NeuronLayerVectorObj", { codeframe::VariantValue("href", "../../../Motion.MotionVector") } ); // own motor command, previous step
    (void)inputs.Create ( "NeuronLayerVector", "NeuronLayerVectorObj", { codeframe::VariantValue("href", "../../../Motion.MotionSense") } );  // real movement
    (void)inputs.Create ( "NeuronLayerVector", "NeuronLayerVectorObj", { codeframe::VariantValue("href", "../../../Vision.DangerVector") } ); // added to older brains without moving their inputs
    (void)inputs.Create ( "NeuronLayerVector", "NeuronLayerVectorObj", { codeframe::VariantValue("href", "../../../Energy.PainVector") } );   // appended after the danger sense
    (void)inputs.Create ( "NeuronLayerVector", "NeuronLayerVectorObj", { codeframe::VariantValue("href", "../../../Vision.MechanismVector") } ); // last, also appended
    (void)outputs.Create( "NeuronLayerVector", "NeuronLayerVectorObj", { codeframe::VariantValue("href", "../../../Motion.MotionVector") } );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void ArtificialNeuronEngine::CopyWiringFrom(ArtificialNeuronEngine& parent)
{
    NeuronLayerContainer*  sources[2] = { &parent.m_InputsObjects, &parent.m_OutputsObjects };
    codeframe::ObjectNode* targets[2] = { &m_InputsObjects       , &m_OutputsObjects        };

    for (uint32_t k = 0U; k < 2U; k++)
    {
        for (unsigned int n = 0U; n < sources[k]->Count(); n++)
        {
            smart_ptr<NeuronLayer> layer = smart_dynamic_pointer_cast<NeuronLayer>(sources[k]->Get(n));

            if (smart_ptr_isValid(layer) == false)
            {
                continue;
            }

            const bool        isRay     = (dynamic_cast<NeuronLayerRay*>(smart_ptr_getRaw(layer)) != nullptr);
            const std::string className = isRay ? "NeuronLayerRay" : "NeuronLayerVector";
            const std::string objName   = className + "Obj";

            (void)targets[k]->Create(className, objName, { codeframe::VariantValue("href", layer->GetLink()) });
        }
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void ArtificialNeuronEngine::EnsureVectorInput(const std::string& link)
{
    // First layer with this link is kept, input synapses address inputs by position
    int first = -1;

    for (unsigned int n = 0U; (n < m_InputsObjects.Count()) && (first < 0); n++)
    {
        smart_ptr<NeuronLayer> layer = smart_dynamic_pointer_cast<NeuronLayer>(m_InputsObjects.Get(n));

        if (smart_ptr_isValid(layer) && (layer->GetLink() == link))
        {
            first = (int)n;
        }
    }

    // Extra copies (added by an older build) are removed, backward because Dispose erases
    for (int n = (int)m_InputsObjects.Count() - 1; n > first; n--)
    {
        smart_ptr<NeuronLayer> layer = smart_dynamic_pointer_cast<NeuronLayer>(m_InputsObjects.Get(n));

        if ((first >= 0) && smart_ptr_isValid(layer) && (layer->GetLink() == link))
        {
            (void)m_InputsObjects.Dispose(layer);
        }
    }

    if (first < 0)
    {
        codeframe::ObjectNode& inputs = m_InputsObjects;
        (void)inputs.Create( "NeuronLayerVector", "NeuronLayerVectorObj", { codeframe::VariantValue("href", link) } );
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void ArtificialNeuronEngine::Prepare()
{
    CollectInputs();

    uint32_t outputCount = 0U;
    BuildPorts(m_NeuronCellPool.GetInputSegments(), outputCount);

    m_NeuronCellPool.Prepare(m_vectInData, outputCount, m_ports);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void ArtificialNeuronEngine::Finish()
{
    m_NeuronCellPool.Finish(m_vectOutData);
    ProcesseOutputs();
}

/*****************************************************************************/
/**
  * @brief Input ports follow the input segments, output ports the output
  *        layers. Values are already encoded to 0..1 by the layers with
  *        fixed ranges (see InputRange)
 **
******************************************************************************/
void ArtificialNeuronEngine::BuildPorts(const DrawableSpikingNeuralNetwork::Segments& inputs, uint32_t& outputCount)
{
    m_ports.clear();
    outputCount = 0U;

    auto addPort = [this](const std::string& name, const SnnPortDirection direction, const uint32_t size)
    {
        if (size == 0U)
        {
            return;
        }

        SnnPortDesc port;
        std::memset(&port, 0, sizeof(port));
        port.structSize = sizeof(SnnPortDesc);
        std::snprintf(port.name, sizeof(port.name), "%s", name.c_str());
        port.direction  = direction;
        port.size       = size;
        port.rawMin     = 0.0F;
        port.rawMax     = 1.0F;
        m_ports.push_back(port);
    };

    for (const auto& segment : inputs)
    {
        addPort(segment.name, SNN_PORT_INPUT, segment.count);
    }

    for (uint32_t n = 0U; n < m_OutputsObjects.Count(); n++)
    {
        smart_ptr<NeuronLayer> layer = smart_dynamic_pointer_cast<NeuronLayer>(m_OutputsObjects.Get(n));

        if (smart_ptr_isValid(layer))
        {
            addPort(SegmentName(layer->GetLink(), false), SNN_PORT_OUTPUT, layer->size());
            outputCount += layer->size();
        }
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void ArtificialNeuronEngine::CollectInputs()
{
    m_vectInData.clear();

    DrawableSpikingNeuralNetwork::Segments segments;

    for ( unsigned int n = 0U; n < m_InputsObjects.Count(); n++ )
    {
        smart_ptr<NeuronLayer> neuronLayerObj = smart_dynamic_pointer_cast<NeuronLayer>(m_InputsObjects.Get( n ));

        if (smart_ptr_isValid(neuronLayerObj))
        {
            // A ray layer gives two values per ray, so the size is taken from the vector
            const uint32_t start = m_vectInData.size();
            float          rawMin;
            float          rawMax;

            InputRange(neuronLayerObj->GetLink(), rawMin, rawMax);
            neuronLayerObj->SetRange(rawMin, rawMax);
            neuronLayerObj->GiveData(m_vectInData);
            segments.push_back({ SegmentName(neuronLayerObj->GetLink(), true), start, (uint32_t)m_vectInData.size() - start });
        }
    }

    m_NeuronCellPool.SetInputSegments(segments);
}

/*****************************************************************************/
/**
  * @brief Short name of the sense or muscle a layer is linked to
 **
******************************************************************************/
std::string ArtificialNeuronEngine::SegmentName(const std::string& link, const bool input)
{
    if (link.find("VisionVector") != std::string::npos) { return "Vision"; }
    if (link.find("EnergyVector") != std::string::npos) { return "Energy"; }
    if (link.find("ScentVector")  != std::string::npos) { return "Scent"; }
    if (link.find("MotionSense")  != std::string::npos) { return "Movement"; }
    if (link.find("DangerVector") != std::string::npos) { return "Danger"; }
    if (link.find("PainVector")   != std::string::npos) { return "Pain"; }
    if (link.find("MechanismVector") != std::string::npos) { return "Mechanism"; }
    if (link.find("MotionVector") != std::string::npos) { return input ? "Motor copy" : "Motor"; }

    const std::size_t dot = link.find_last_of('.');
    return (dot != std::string::npos) ? link.substr(dot + 1U) : link;
}

/*****************************************************************************/
/**
  * @brief Fixed raw range of a sense, encoded to 0..1. Energy fill, scent and
  *        motor rates are 0..1, measured movement is -1..1, vision distance
  *        goes up to the ray length
 **
******************************************************************************/
void ArtificialNeuronEngine::InputRange(const std::string& link, float& rawMin, float& rawMax) const
{
    rawMin = 0.0F;
    rawMax = 1.0F;

    if (link.find("VisionVector") != std::string::npos)
    {
        rawMax = std::max(m_visionLength, 1.0F);
    }
    else if (link.find("MotionSense") != std::string::npos)
    {
        rawMin = -1.0F;
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void ArtificialNeuronEngine::ProcesseOutputs()
{
    uint32_t vectPos = 0U;
    uint32_t vectSize = 0U;

    DrawableSpikingNeuralNetwork::Segments segments;

    for ( uint32_t n = 0U; n < m_OutputsObjects.Count(); n++ )
    {
        smart_ptr<NeuronLayer> neuronLayerObj = smart_dynamic_pointer_cast<NeuronLayer>(m_OutputsObjects.Get( n ));

        if (smart_ptr_isValid(neuronLayerObj))
        {
            segments.push_back({ SegmentName(neuronLayerObj->GetLink(), false), vectPos, neuronLayerObj->size() });

            vectPos += neuronLayerObj->TakeData(m_vectOutData, vectPos);
            vectSize += neuronLayerObj->size();
        }
    }

    m_NeuronCellPool.SetOutputSegments(segments);

    if (m_vectOutData.size() != vectSize)
    {
        m_vectOutData.resize(vectSize);
    }
}
