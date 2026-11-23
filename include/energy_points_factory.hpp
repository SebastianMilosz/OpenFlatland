#ifndef ENERGY_POINTS_FACTORY_HPP_INCLUDED
#define ENERGY_POINTS_FACTORY_HPP_INCLUDED

#include <sigslot.h>
#include <serializable_object.hpp>
#include <serializable_object_container.hpp>
#include <extpoint2d.hpp>

#include <random>

#include "const_element.hpp"
#include "energy_point.hpp"

/*****************************************************************************/
/**
  * @brief Keeps energy points in the world: removes eaten ones and spawns
  *        new ones at random positions inside the spawn area
 **
******************************************************************************/
class EnergyPointsFactory : public codeframe::ObjectContainer
{
        CODEFRAME_META_CLASS_NAME( "EnergyPointsFactory" );
        CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
                 EnergyPointsFactory( const std::string& name, ObjectNode* parent );
        virtual ~EnergyPointsFactory() = default;

        codeframe::Property<int                    > MaxCount;
        codeframe::Property<float                  > SpawnChance;
        codeframe::Property< codeframe::Point2D<int> > AreaStart;
        codeframe::Property< codeframe::Point2D<int> > AreaEnd;
        codeframe::Property<float                  > InitialEnergy;
        codeframe::Property<float                  > MaxEnergy;
        codeframe::Property<float                  > GrowRate;

        smart_ptr<EnergyPoint> CreatePoint( const codeframe::Point2D<int>& position );

        void Update();

        signal1< smart_ptr<ConstElement> > signalElementAdd;
        signal1< smart_ptr<ConstElement> > signalElementDel;

    protected:
        smart_ptr<codeframe::Object> Create(
                                             const std::string& className,
                                             const std::string& objName,
                                             const std::vector<codeframe::VariantValue>& params = std::vector<codeframe::VariantValue>()
                                           );

    private:
        void RemoveEaten();
        void Spawn();
        unsigned int ValidCount();

        std::mt19937 m_generator;
};

#endif // ENERGY_POINTS_FACTORY_HPP_INCLUDED
