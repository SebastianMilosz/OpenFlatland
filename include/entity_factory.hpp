#ifndef ENTITYFACTORY_HPP
#define ENTITYFACTORY_HPP

#include <sigslot.h>
#include <serializable_object_node.hpp>
#include <serializable_object.hpp>
#include <serializable_object_container.hpp>

#include "world.hpp"
#include "entity.hpp"

class EntityFactory : public codeframe::ObjectContainer
{
        CODEFRAME_META_CLASS_NAME( "EntityFactory" );
        CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
        EntityFactory( const std::string& name, ObjectNode* parent );
        virtual ~EntityFactory() = default;

        codeframe::Property<float> InitialEnergy;

        smart_ptr<Entity> Create( int x, int y, int z );

        // Removes the physics body before the object, used by every delete path
        using codeframe::ObjectContainer::Dispose;
        bool Dispose( smart_ptr<codeframe::ObjectNode> obj ) override;

        signal1< smart_ptr<Entity> > signalEntityAdd;
        signal1< smart_ptr<Entity> > signalEntityDel;
        signal1< codeframe::Point2D<int> > signalEntityDied; ///< Position [px], only for death by starvation

        // Creature owning the given shell, invalid when it is not in the factory (anymore)
        smart_ptr<Entity> Find( const EntityShell* shell );

        void CalculateNeuralNetworks();
        void UpdateLife();

    protected:
        smart_ptr<codeframe::Object> Create(
                                             const std::string& className,
                                             const std::string& objName,
                                             const std::vector<codeframe::VariantValue>& params = std::vector<codeframe::VariantValue>()
                                           );

    private:

};

#endif // ENTITYFACTORY_HPP
