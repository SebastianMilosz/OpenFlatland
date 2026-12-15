#ifndef NEURON_LAYER_RAY_HPP_INCLUDED
#define NEURON_LAYER_RAY_HPP_INCLUDED

#include <sigslot.h>

#include <thrust/device_vector.h>
#include <thrust/random.h>
#include <thrust/generate.h>
#include <thrust/sort.h>

#include "entity_vision_node.hpp"
#include "neuron_layer.hpp"

class NeuronLayerRay : public NeuronLayer
{
    CODEFRAME_META_CLASS_NAME( "NeuronLayerRay" );
    CODEFRAME_META_BUILD_TYPE( codeframe::DYNAMIC );

    public:
        enum class Layer
        {
            LAYER_DISTANCE = 0U,
            LAYER_FIXTURE = 1U
        };

                 NeuronLayerRay( const std::string& name, ObjectNode* parent, const std::string& link );
        virtual ~NeuronLayerRay() = default;

        codeframe::Property< thrust::host_vector<RayData> > Data;
        codeframe::Property<float> MaxDistance;
        codeframe::Property<float> MinDistance;
        codeframe::Property<float> MaxFixture;
        codeframe::Property<float> MinFixture;

        uint32_t size() const override;
        void GiveData(thrust::host_vector<float>& vectData) override;
        uint32_t TakeData(thrust::host_vector<float>& vectData, uint32_t vectPos) override;
        std::string GetLink() const override { return Data.ConstInfo().GetReferencePath(); }

    private:
        static constexpr float FIXTURE_MIN = 0.0F;
        static constexpr float FIXTURE_MAX = 1.0F;

        static float FoodSignal(const uint32_t fixture);
};

#endif // NEURON_LAYER_RAY_HPP_INCLUDED
