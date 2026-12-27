#ifndef ENVIRONMENT_MECHANISMS_HPP_INCLUDED
#define ENVIRONMENT_MECHANISMS_HPP_INCLUDED

#include <sigslot.h>
#include <serializable_object.hpp>
#include <serializable_object_container.hpp>

#include "mechanism.hpp"

/*****************************************************************************/
/**
  * @brief Moving parts of the world (Mechanism): boulders, gates, sweepers,
  *        plates and doors. Stored in the configuration, driven once per
  *        step: gates by the simulated time, doors by the plates of their link
 **
******************************************************************************/
class EnvironmentMechanisms : public codeframe::ObjectContainer
{
        CODEFRAME_META_CLASS_NAME( "EnvironmentMechanisms" );
        CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
        struct Statistics
        {
            uint32_t mechanisms    = 0U;
            uint32_t platePresses  = 0U; ///< Since the start, all plates
            uint32_t doorOpenings  = 0U; ///< Since the start, all doors
            uint32_t boulders      = 0U;
            uint32_t bouldersMoved = 0U; ///< Now away from home
            uint32_t boulderResets = 0U; ///< Since the start, brought home
            uint32_t doorsOpen     = 0U; ///< Now more than half open
            uint32_t gatesOpen     = 0U; ///< Now more than half open
        };

                 EnvironmentMechanisms( const std::string& name, ObjectNode* parent );
        virtual ~EnvironmentMechanisms() = default;

        codeframe::Property<bool> Enabled;

        // New part of a kind at a place, the other settings are the defaults
        smart_ptr<Mechanism> CreateMechanism( const std::string& kind, const codeframe::Point2D<int>& position );

        // Removes the physics body before the object, used by every delete path
        using codeframe::ObjectContainer::Dispose;
        bool Dispose( smart_ptr<codeframe::ObjectNode> obj ) override;

        // Once per step, after the world was synchronized
        void Update( const float stepTime );

        Statistics GetStatistics();

        signal1< smart_ptr<ConstElement> > signalElementAdd;
        signal1< smart_ptr<ConstElement> > signalElementDel;

    protected:
        smart_ptr<codeframe::Object> Create(
                                             const std::string& className,
                                             const std::string& objName,
                                             const std::vector<codeframe::VariantValue>& params = std::vector<codeframe::VariantValue>()
                                           );

    private:
        smart_ptr<Mechanism> GetMechanism( const unsigned int index );

        float m_time; ///< Simulated seconds since the start
};

#endif // ENVIRONMENT_MECHANISMS_HPP_INCLUDED
