#include "artificial_neuron_engine.hpp"
#include "neuron_layer_ray.hpp"
#include "neuron_layer_vector.hpp"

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
    m_NeuronCellPool("NeuronCellPool", this)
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
    (void)outputs.Create( "NeuronLayerVector", "NeuronLayerVectorObj", { codeframe::VariantValue("href", "../../../Motion.MotionVector") } );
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
void ArtificialNeuronEngine::Calculate()
{
    CollectInputs();
    m_NeuronCellPool.Calculate(m_vectInData, m_vectOutData);
    ProcesseOutputs();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void ArtificialNeuronEngine::CollectInputs()
{
    m_vectInData.clear();

    for ( unsigned int n = 0U; n < m_InputsObjects.Count(); n++ )
    {
        smart_ptr<NeuronLayer> neuronLayerObj = smart_dynamic_pointer_cast<NeuronLayer>(m_InputsObjects.Get( n ));

        if (smart_ptr_isValid(neuronLayerObj))
        {
            neuronLayerObj->GiveData(m_vectInData);
        }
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
    for ( uint32_t n = 0U; n < m_OutputsObjects.Count(); n++ )
    {
        smart_ptr<NeuronLayer> neuronLayerObj = smart_dynamic_pointer_cast<NeuronLayer>(m_OutputsObjects.Get( n ));

        if (smart_ptr_isValid(neuronLayerObj))
        {
            vectPos += neuronLayerObj->TakeData(m_vectOutData, vectPos);
            vectSize += neuronLayerObj->size();
        }
    }

    if (m_vectOutData.size() != vectSize)
    {
        m_vectOutData.resize(vectSize);
    }
}
